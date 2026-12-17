"""Lazy model loading and device recovery for the benchmark workstation."""

from __future__ import annotations

import gc
import html
import importlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

from PIL import Image

OCR_PROMPT = "Transcribe all visible text in reading order. Keep Persian spelling, digits and punctuation. Return only the transcription."
PARSE_PROMPT = "Transcribe this document into Markdown in its reading order. Write tables as HTML if cells span rows or columns. Return only the document."
CALENDAR_REQUEST = "\nReturn a JSON object with answer and calendar. Use jalali, gregorian, or unknown for calendar."
REGION_LABELS = {
    "text": "paragraph",
    "paragraph_title": "section_header",
    "heading": "section_header",
    "sectionheader": "section_header",
    "section_header": "section_header",
    "title": "title",
    "doc_title": "title",
    "image": "figure",
    "picture": "figure",
    "listitem": "list",
    "list_item": "list",
    "pageheader": "header",
    "pagefooter": "footer",
    "table_caption": "caption",
    "figure_caption": "caption",
    "figure_title": "caption",
    "table_title": "caption",
    "display_formula": "formula",
    "inline_formula": "formula",
    "number": "page_number",
    "seal": "stamp",
    "code": "code",
    "grid_fallback": "table",
    "rule": "separator",
    "list": "list",
}


def model_label(label: str) -> str:
    key = str(label).strip().casefold().replace("-", "_").replace(" ", "_")
    return REGION_LABELS.get(key, key or "unknown")


class Unavailable(RuntimeError):
    """A model or a requested capability is unavailable."""


def cuda_oom(error: Exception) -> bool:
    message = str(error).casefold()
    return (
        error.__class__.__name__ in {"OutOfMemoryError", "CUDAOutOfMemoryError"}
        or "cublas_status_alloc_failed" in message
        or (
            "out of memory" in message
            and any(word in message for word in ("cuda", "gpu"))
        )
    )


def initial_device(requested: str) -> str:
    if requested != "auto":
        return requested
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible in {"", "-1"}:
        return "cpu"
    try:
        torch = importlib.import_module("torch")
        if torch.cuda.is_available():
            return "cuda"
    except (ImportError, OSError):
        pass
    try:
        return (
            "cuda" if importlib.import_module("paddle").is_compiled_with_cuda() else "cpu"
        )
    except (ImportError, OSError):
        return "cpu"


def release_memory() -> None:
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        with suppress(RuntimeError):
            torch.cuda.empty_cache()
    paddle = sys.modules.get("paddle")
    if paddle is not None and paddle.is_compiled_with_cuda():
        with suppress(RuntimeError, AttributeError):
            paddle.device.cuda.empty_cache()


def fetch_model(
    spec: dict[str, Any], offline: bool, *, patterns: list[str] | None = None
) -> Path:
    hub = importlib.import_module("huggingface_hub")
    return Path(
        hub.snapshot_download(
            spec["checkpoint"],
            revision=spec["revision"],
            local_files_only=offline,
            allow_patterns=patterns,
        )
    )


class TransformersModel:
    def __init__(self, name: str, spec: dict[str, Any], device: str, settings: Any):
        self.device = device
        self.settings = settings
        self.name = name
        self.torch = importlib.import_module("torch")
        transformers = importlib.import_module("transformers")
        self.dtype = self.torch.float32
        if device == "cuda":
            self.dtype = (
                self.torch.bfloat16
                if self.torch.cuda.is_bf16_supported()
                else self.torch.float16
            )
        kwargs = {"revision": spec["revision"], "local_files_only": settings.offline}
        self.processor = transformers.AutoProcessor.from_pretrained(
            spec["checkpoint"], **kwargs
        )
        self.model = (
            transformers.AutoModelForImageTextToText.from_pretrained(
                spec["checkpoint"],
                dtype=self.dtype,
                **kwargs,
            )
            .eval()
            .to(device)
        )

    def call(self, task: str, image: Image.Image | None, query: str) -> dict[str, Any]:
        if task == "tokenizer":
            return round_trip(self.processor.tokenizer, query)
        if image is None:
            raise ValueError("An image is required")
        if task == "vqa":
            prompt = (
                "Answer the question from the document with a short answer. "
                "Return 'unanswerable' if the answer cannot be read.\n" + query
            )
        elif task == "parse":
            prompt = PARSE_PROMPT
        else:
            prompt = "Text Recognition:" if self.name == "glm-ocr" else OCR_PROMPT
        kwargs = {"enable_thinking": False} if self.name != "glm-ocr" else {}
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            **kwargs,
        ).to(self.device, dtype=self.dtype)
        cap = (
            min(512, self.settings.max_new_tokens)
            if task == "vqa"
            else self.settings.max_new_tokens
        )
        with self.torch.inference_mode():
            sequence = self.model.generate(**inputs, do_sample=False, max_new_tokens=cap)
        output = sequence[0, inputs["input_ids"].shape[-1] :]
        value = self.processor.decode(output, skip_special_tokens=True)
        key = "markdown" if task == "parse" else "text"
        if task == "vqa" and query.endswith(CALENDAR_REQUEST):
            with suppress(ValueError, KeyError, TypeError):
                payload = json.loads(value)
                return {
                    "text": str(payload["answer"]),
                    "calendar": str(payload["calendar"]),
                }
        return {key: value, "truncated": len(output) >= cap}


def round_trip(tokenizer: Any, text: str) -> dict[str, Any]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    return {
        "tokens": len(ids),
        "decoded": tokenizer.decode(ids, clean_up_tokenization_spaces=False),
    }


@contextmanager
def upstream_imports(path: Path) -> Iterator[None]:
    sys.path.insert(0, str(path))
    try:
        yield
    finally:
        sys.path.remove(str(path))


class Bina:
    def __init__(self, spec: dict[str, Any], device: str, settings: Any):
        self.path = fetch_model(
            spec,
            settings.offline,
            patterns=[
                "*.py",
                "*.json",
                "*.safetensors",
                "*.txt",
                "*.model",
                "*.jinja",
                "*.tiktoken",
            ],
        )
        torch = importlib.import_module("torch")
        hf = importlib.import_module("transformers")
        self.torch = torch
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        self.model = (
            hf.AutoModel.from_pretrained(
                self.path,
                local_files_only=True,
                trust_remote_code=True,
                dtype=dtype,
            )
            .eval()
            .to(device)
        )
        self.processor = hf.AutoProcessor.from_pretrained(
            self.path,
            local_files_only=True,
            trust_remote_code=True,
        )
        self.config = hf.GenerationConfig.from_pretrained(
            self.path, local_files_only=True
        )
        self.config.max_new_tokens = min(2048, settings.max_new_tokens)
        module_spec = importlib.util.spec_from_file_location(
            "persdocbench_bina_upstream", self.path / "run_ocr.py"
        )
        if not module_spec or not module_spec.loader:
            raise Unavailable("Bina's pinned run_ocr.py is missing")
        self.driver = importlib.util.module_from_spec(module_spec)
        with upstream_imports(self.path):
            module_spec.loader.exec_module(self.driver)

    def call(self, task: str, image: Image.Image | None, query: str) -> dict[str, Any]:
        if task == "tokenizer":
            return round_trip(self.processor.tokenizer, query)
        mode = "markup" if task == "parse" else "ocr"
        with upstream_imports(self.path), self.torch.inference_mode():
            result = self.driver.recognize_image(
                self.model,
                self.processor,
                image,
                self.config,
                task=mode,
                policy="layout-v2",
                table_column_order="rtl",
            )
        return {
            "markdown" if task == "parse" else "text": result["ocr_prediction"],
            "truncated": any(item["selected"]["capped"] for item in result["records"]),
        }


class Parisa:
    def __init__(self) -> None:
        self.model = importlib.import_module("parisaocr").OCR()

    def call(self, task: str, image: Image.Image | None, query: str) -> dict[str, Any]:
        if task != "ocr" or image is None:
            raise Unavailable("ParisaOCR supports printed text OCR")
        with tempfile.TemporaryDirectory(prefix="persdocbench-parisa-") as work:
            path = Path(work) / "page.png"
            image.save(path)
            return {"text": str(self.model.text(str(path)))}


class Surya:
    def __init__(self, spec: dict[str, Any], device: str, settings: Any):
        path = fetch_model(
            spec,
            settings.offline,
            patterns=[
                "*.py",
                "*.json",
                "*.safetensors",
                "*.txt",
                "*.model",
                "*.jinja",
            ],
        )
        os.environ["SURYA_MODEL_CHECKPOINT"] = str(path)
        os.environ["TORCH_DEVICE"] = device
        config = importlib.import_module("surya.settings").settings
        config.SURYA_MODEL_CHECKPOINT = str(path)
        config.TORCH_DEVICE = device
        manager = importlib.import_module("surya.inference").SuryaInferenceManager()
        self.model = importlib.import_module("surya.recognition").RecognitionPredictor(
            manager
        )

    def call(self, task: str, image: Image.Image | None, query: str) -> dict[str, Any]:
        if image is None:
            raise ValueError("An image is required")
        result = self.model([image])[0]
        markup = "\n\n".join(block.html for block in result.blocks)
        if task == "ocr":
            return {"text": markup_to_text(markup)}
        return {
            "markdown": markup,
            "regions": [
                {"type": model_label(block.label), "bbox": list(block.bbox)}
                for block in result.blocks
            ],
        }


class Paddle:
    def __init__(self, spec: dict[str, Any], device: str, settings: Any):
        local = fetch_model(
            spec,
            settings.offline,
            patterns=[
                "*.py",
                "*.json",
                "*.safetensors",
                "*.txt",
                "*.model",
                "*.jinja",
                "*.yml",
            ],
        )
        self.model = importlib.import_module("paddleocr").PaddleOCRVL(
            pipeline_version="v1",
            vl_rec_model_dir=str(local),
            device="gpu:0" if device == "cuda" else "cpu",
        )
        self.np = importlib.import_module("numpy")
        self.tokenizer: Any = None
        self.tokenizer_error = "not loaded"
        try:
            transformers = importlib.import_module("transformers")
            self.tokenizer = transformers.AutoTokenizer.from_pretrained(
                str(local),
                local_files_only=settings.offline,
                trust_remote_code=True,
            )
        except Exception as exc:
            self.tokenizer_error = f"{type(exc).__name__}: {exc}"

    def call(self, task: str, image: Image.Image | None, query: str) -> dict[str, Any]:
        if task == "tokenizer":
            if self.tokenizer is None:
                raise Unavailable(
                    f"PaddleOCR-VL tokenizer could not load: {self.tokenizer_error}"
                )
            return round_trip(self.tokenizer, query)
        if image is None:
            raise ValueError(f"PaddleOCR-VL {task} requires a page image")
        result = next(iter(self.model.predict(self.np.asarray(image)[:, :, ::-1].copy())))
        data = result.json.get("res", result.json)
        parsed = data.get("parsing_res_list", [])
        if task == "ocr":
            text = "\n".join(
                markup_to_text(str(block.get("block_content", "")))
                for block in parsed
                if block.get("block_label") not in {"image", "figure"}
            )
            return {"text": text}
        output: dict[str, Any] = {
            "markdown": result.markdown["markdown_texts"],
            "regions": [
                {"type": model_label(block["block_label"]), "bbox": block["block_bbox"]}
                for block in parsed
                if block.get("block_bbox") is not None
            ],
        }
        detector = data.get("layout_det_res")
        if detector is not None:
            output["layout"] = [
                {
                    "type": model_label(box["label"]),
                    "bbox": box["coordinate"],
                    "score": box["score"],
                }
                for box in detector["boxes"]
            ]
        return output


def markup_to_text(markup: str) -> str:
    # Keep glyphs and formatting-sensitive characters in the OCR stream.
    return html.unescape(re.sub(r"<[a-z/][^>]*>", " ", markup, flags=re.I))


def field(value: Any, name: str, default: Any = None) -> Any:
    """Read a key from a dict or an attribute from an object."""
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def box_from_pdf(box: Any, scale_x: float, scale_y: float) -> list[int]:
    """LiteParse reports viewport boxes as x/y/width/height; score in page pixels."""
    x = float(field(box, "x", 0.0))
    y = float(field(box, "y", 0.0))
    width = float(field(box, "width", 0.0))
    height = float(field(box, "height", 0.0))
    return [
        round(x * scale_x),
        round(y * scale_y),
        round((x + width) * scale_x),
        round((y + height) * scale_y),
    ]


def scale_factors(page: Any, image: Image.Image) -> tuple[float, float]:
    width = float(field(page, "width", 0.0) or 0.0)
    height = float(field(page, "height", 0.0) or 0.0)
    if width <= 0 or height <= 0:
        return 1.0, 1.0
    return image.width / width, image.height / height


class OCRia:
    """OCRia-nano-1.5 through LiteParse (CPU ONNX pipeline)."""

    def __init__(self, spec: dict[str, Any], device: str, settings: Any):
        if device != "cpu":
            raise Unavailable(
                "OCRia-nano-1.5 is a CPU ONNX pipeline; LiteParse does not use CUDA"
            )
        liteparse = importlib.import_module("liteparse")
        if hasattr(liteparse, "models"):
            try:
                liteparse.models.pull("ocria-nano")
            except Exception as exc:  # models may already be present, offline
                print(
                    f"OCRia model pull skipped: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
        kwargs: dict[str, Any] = {
            "ocr_enabled": True,
            "ocr_backend": "ocria-nano",
            "quiet": True,
            "num_workers": 1,
        }
        try:
            self.parser = liteparse.LiteParse(extract_blocks=True, **kwargs)
        except TypeError:
            self.parser = liteparse.LiteParse(**kwargs)

    def call(self, task: str, image: Image.Image | None, query: str) -> dict[str, Any]:
        if image is None:
            raise ValueError("An image is required")
        if task not in {"ocr", "parse"}:
            raise Unavailable(f"OCRia-nano-1.5 does not expose the {task} task")
        with tempfile.TemporaryDirectory(prefix="persdocbench-ocria-") as work:
            source = Path(work) / "page.png"
            image.save(source)
            result = self.parser.parse(str(source))
        page = result.pages[0] if getattr(result, "pages", None) else result
        text = field(page, "text", None)
        if text is None:
            text = getattr(result, "text", "")
        if task == "ocr":
            return {"text": str(text)}
        scale_x, scale_y = scale_factors(page, image)
        blocks = field(page, "blocks", None) or []
        regions = [
            {
                "type": model_label(field(block, "kind", "text")),
                "bbox": box_from_pdf(field(block, "bbox", {}), scale_x, scale_y),
            }
            for block in blocks
            if field(block, "bbox", None) is not None
        ]
        return {
            "markdown": getattr(result, "text", "") or str(text),
            "regions": regions,
        }


class Ketab:
    """Ketab OCR (iw4p/ketab-ocr): Persian printed-text line reader on ONNX CPU."""

    def __init__(self, spec: dict[str, Any], device: str, settings: Any):
        if device != "cpu":
            raise Unavailable("Ketab OCR is an ONNX CPU reader")
        path = fetch_model(
            spec,
            settings.offline,
            patterns=["models/*.onnx", "book/lines.onnx", "config.json"],
        )
        version = str(spec.get("version", "v10"))
        model_path = path / "models" / f"{version}.onnx"
        if not model_path.is_file():
            raise Unavailable(f"Ketab OCR {version} weights are missing at {model_path}")
        lines = path / "book" / "lines.onnx"
        reader = importlib.import_module("ketab_ocr").KetabOCR
        self.model = reader(
            str(model_path), lines=str(lines) if lines.is_file() else None
        )

    def call(self, task: str, image: Image.Image | None, query: str) -> dict[str, Any]:
        if task != "ocr" or image is None:
            raise Unavailable("Ketab OCR reads printed Persian text lines only")
        return {"text": str(self.model.read(image))}


class Command:
    def __init__(
        self,
        argv: list[str],
        spec: dict[str, Any],
        device: str,
        timeout: int,
        offline: bool,
    ):
        self.argv = argv
        self.spec = spec
        self.device = device
        self.timeout = timeout
        self.offline = offline

    def call(self, task: str, image: Image.Image | None, query: str) -> dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix="persdocbench-model-") as work:
            image_path = None
            if image is not None:
                image_path = str(Path(work) / "page.png")
                image.save(image_path)
            request = {
                "task": task,
                "image": image_path,
                "query": query,
                "device": self.device,
                "checkpoint": self.spec["checkpoint"],
                "revision": self.spec["revision"],
                "offline": self.offline,
            }
            env = dict(os.environ)
            if self.device == "cpu":
                env["CUDA_VISIBLE_DEVICES"] = ""
            if self.offline:
                env["HF_HUB_OFFLINE"] = "1"
            run = subprocess.run(
                self.argv,
                input=json.dumps(request, ensure_ascii=False),
                text=True,
                encoding="utf-8",
                capture_output=True,
                timeout=self.timeout,
                env=env,
                check=False,
            )
            if run.returncode:
                raise RuntimeError(
                    f"Backend exited {run.returncode}. {run.stderr[-1500:]}"
                )
            value = json.loads(run.stdout)
            if not isinstance(value, dict):
                raise ValueError("Backend must return a JSON object")
            return value


def load_backend(name: str, spec: dict[str, Any], device: str, settings: Any) -> Any:
    if name in settings.commands:
        return Command(
            settings.commands[name], spec, device, settings.timeout, settings.offline
        )
    if name == "bina-koochik":
        return Bina(spec, device, settings)
    if name == "parisaocr":
        return Parisa()
    if name == "surya-2":
        return Surya(spec, device, settings)
    if name == "paddleocr-vl":
        return Paddle(spec, device, settings)
    if name == "ocria-nano-1.5":
        return OCRia(spec, device, settings)
    if name == "ketab-ocr":
        return Ketab(spec, device, settings)
    if name.startswith("qwen3.5-") or name in {"nuqta", "xiaomi-ocr-0", "glm-ocr"}:
        return TransformersModel(name, spec, device, settings)
    raise Unavailable(f"Configure the publisher's runtime for {name} using --commands")


class RecoveringModel:
    def __init__(self, name: str, spec: dict[str, Any], settings: Any):
        self.name = name
        self.spec = spec
        self.settings = settings
        self.device = (
            "cpu"
            if name == "parisaocr" and name not in settings.commands
            else initial_device(settings.device)
        )
        self.model: Any = None
        self.events: list[dict[str, str]] = []
        self.failure: str | None = None

    def load(self) -> None:
        for attempt in range(2):
            try:
                self.model = load_backend(
                    self.name, self.spec, self.device, self.settings
                )
                return
            except Exception as exc:
                message = str(exc).casefold()
                transient = isinstance(exc, (ConnectionError, TimeoutError)) or any(
                    item in message
                    for item in ("timed out", "connection reset", "503", "502", "429")
                )
                if attempt or not transient or self.settings.offline or cuda_oom(exc):
                    raise
                self.events.append({"event": "load_retry", "device": self.device})
            time.sleep(2)

    def call(
        self, task: str, image: Image.Image | None, query: str = ""
    ) -> dict[str, Any]:
        if self.failure is not None:
            raise Unavailable(self.failure)
        loading = self.model is None
        try:
            if loading:
                self.load()
            value: dict[str, Any] = self.model.call(task, image, query)
            return value
        except Exception as exc:
            if not (self.device == "cuda" and cuda_oom(exc)):
                if loading:
                    self.failure = f"{type(exc).__name__}: {exc}"
                raise
            self.events.append({"event": "cuda_oom_cpu_fallback", "task": task})
        self.close()
        self.device = "cpu"
        try:
            self.load()
        except Exception as exc:
            self.failure = f"CPU reload failed: {type(exc).__name__}: {exc}"
            raise
        value = self.model.call(task, image, query)
        return value

    def close(self) -> None:
        self.model = None
        release_memory()
