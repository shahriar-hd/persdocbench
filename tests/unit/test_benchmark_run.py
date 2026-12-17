"""Metric contracts and the full workflow using fixtures and an offline adapter."""

from __future__ import annotations

import io
import json
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from persdocbench.adapters import benchmark as adapters
from persdocbench.evaluation import benchmark, pilot
from persdocbench.evaluation.layout_metrics import (
    Region,
    layout_intervals,
    reading_order,
    spatial_nms,
)
from persdocbench.evaluation.table_metrics import (
    markdown_metrics,
    markdown_tables,
    table_metrics,
)
from persdocbench.evaluation.text_metrics import (
    normalize,
    ocr_metrics,
    tokenizer_metrics,
    vqa_metrics,
)


def test_strict_and_l2_keep_persian_distinctions() -> None:
    raw = "  كِتاب\u200cهاي  ۱۲\n"
    assert normalize(raw, "strict") == "كِتاب\u200cهاي ۱۲"
    assert normalize(raw, "L2") == "کِتاب\u200cهای ۱۲"
    result = ocr_metrics("يك ۲", "یک 2")
    assert result["CER/strict/micro"] == (3, 4)
    assert result["CER/L2/micro"] == (1, 4)
    assert result["digit_swap_rate/L2_digits/micro"] == (1, 1)
    assert ocr_metrics("ک", "ککک")["CER/strict/macro"] == (2, 1)
    assert ocr_metrics("ک", "")["CER/strict/macro"] == (1, 1)
    assert "CER/strict/macro" not in ocr_metrics("", "")
    assert tokenizer_metrics("هٔ", 2, "هٔ", "L2")["fertility/L2/micro"] == (2, 1)


def test_layout_uses_confidence_nms_and_reading_sequence() -> None:
    left = Region("paragraph", (0, 0, 20, 20), 0.85)
    right = Region("paragraph", (30, 0, 50, 20), 0.95)
    assert spatial_nms([left, right, left]) == [left, right]
    estimates = layout_intervals(
        {"a": [([right], [right])], "b": [([left], [left])]}, 17, 16
    )
    metric = estimates["mAP@0.5:0.95/class_macro"]
    assert metric["value"] == pytest.approx(1)
    assert metric["ci95"] == pytest.approx([1, 1])
    order = reading_order([right, left], [left, right])
    assert order["order_edit/macro"] == (2, 1)
    assert order["Kendall tau-b/macro"] == (-1, 1)
    assert reading_order([right, left], [left])["unmatched_regions"] == (1, 1)


def test_tables_markdown_and_malformed_prediction() -> None:
    md = "| بخش | مقدار |\n| --- | --- |\n| الف | ۱۲ |"
    tables, text, errors = markdown_tables(md)
    assert len(tables) == 1
    assert not text and errors == 0
    edited, _, _ = markdown_tables(md.replace("۱۲", "12"))
    score = table_metrics(tables, edited, 0)
    assert score["S-TEDS/macro"] == (1, 1)
    assert score["TEDS/strict/macro"][0] < 1
    assert score["table_digit_swap_rate/L2_digits/micro"] == (2, 2)
    assert table_metrics(tables, [], 1)["TEDS/L2/macro"] == (0, 1)
    result = markdown_metrics("# تیتر\n\nداده\n" + md, "**تیتر** داده\n" + md, 0)
    assert result["PersDocBench Markdown/strict/macro"] == (1, 1)


def test_numeric_units_and_unanswerable() -> None:
    question = {"answer_type": "numeric", "answer": 12000, "unit": "ریال"}
    accepted = vqa_metrics(question, "۱۲٬۰۰۰ ریال")
    wrong = vqa_metrics(question, "۱۲٬۰۰۰ تومان")
    assert accepted["numeric_accuracy/micro"] == accepted["unit_match/micro"] == (1, 1)
    assert wrong["numeric_accuracy/micro"] == wrong["unit_match/micro"] == (0, 1)
    assert vqa_metrics({"answerable": False}, "unanswerable") == {
        "abstention_accuracy/micro": (1, 1),
    }


def test_paddle_tokenizer_task_does_not_touch_the_image_pipeline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class FakeTokenizer:
        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            return list(range(len(text)))

        def decode(
            self, ids: list[int], clean_up_tokenization_spaces: bool = True
        ) -> str:
            return "x" * len(ids)

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(*args: object, **kwargs: object) -> FakeTokenizer:
            return FakeTokenizer()

    class FakeTransformers:
        AutoTokenizer = FakeAutoTokenizer

    class ExplodingPipeline:
        def predict(self, image: object) -> list[object]:
            raise AssertionError("tokenizer must not call the image pipeline")

    class FakePaddleOCR:
        pass

    FakePaddleOCR.PaddleOCRVL = staticmethod(  # type: ignore[attr-defined]
        lambda *args, **kwargs: ExplodingPipeline()
    )

    monkeypatch.setattr(
        adapters,
        "fetch_model",
        lambda spec, offline, **kwargs: tmp_path,
    )
    original_import = adapters.importlib.import_module

    def fake_import(name: str) -> object:
        if name == "transformers":
            return FakeTransformers
        if name == "paddleocr":
            return FakePaddleOCR
        return original_import(name)

    monkeypatch.setattr(adapters.importlib, "import_module", fake_import)
    model = adapters.Paddle(
        {"checkpoint": "x", "revision": "y"},
        "cpu",
        SimpleNamespace(offline=True),
    )
    assert model.call("tokenizer", None, "اب") == {"tokens": 2, "decoded": "xx"}
    with pytest.raises(ValueError):
        model.call("ocr", None, "")


def test_cuda_oom_while_loading_reloads_once_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launches = []

    class MockModel:
        def call(
            self, task: str, image: Image.Image | None, query: str
        ) -> dict[str, str]:
            return {"text": "آزمایش"}

    def load(name: str, spec: dict[str, str], device: str, settings: object) -> MockModel:
        launches.append(device)
        if device == "cuda":
            raise RuntimeError("CUDA out of memory")
        return MockModel()

    monkeypatch.setattr(adapters, "load_backend", load)
    model = adapters.RecoveringModel(
        "qwen3.5-2b",
        {},
        SimpleNamespace(device="cuda", commands={}, offline=True),
    )
    assert model.call("ocr", None) == {"text": "آزمایش"}
    assert model.call("ocr", None) == {"text": "آزمایش"}
    assert launches == ["cuda", "cpu"]


def test_pilot_executes_cpu_fallback_and_resumes_from_sqlite(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = tmp_path / "pixel"
    source.mkdir()
    buffer = io.BytesIO()
    Image.new("RGB", (8, 12), "white").save(buffer, format="PNG")
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "sample_type": "page",
                    "sample_id": "page-one",
                    "text": "سلام",
                    "image": {"bytes": buffer.getvalue()},
                }
            ]
        ),
        source / "page-00000.parquet",
    )
    assert (
        pilot.main(["--check", "--persian-pixel", str(source), "--sample-size", "1"]) == 0
    )
    plan = tmp_path / "preflight.json"
    plan.write_text(capsys.readouterr().out, encoding="utf-8")
    adapter = tmp_path / "adapter.py"
    adapter.write_text(
        """import json
import sys
job = json.load(sys.stdin)
if job["device"] == "cuda":
    sys.exit("CUDA out of memory")
print(json.dumps({"text": "سلام"}))
""",
        encoding="utf-8",
    )
    commands = tmp_path / "commands.json"
    commands.write_text(
        json.dumps({"qwen3.5-2b": [sys.executable, str(adapter)]}), encoding="utf-8"
    )
    output = tmp_path / "result"
    args = [
        "--inputs",
        str(plan),
        "--out",
        str(output),
        "--model",
        "qwen3.5-2b",
        "--commands",
        str(commands),
        "--device",
        "cuda",
        "--offline",
    ]
    assert benchmark.main(args) == 0
    report = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    version = report["models"]["qwen3.5-2b"]
    outcome = version["cohorts"]["persian_pixel/page"]
    assert outcome["metrics"]["CER/strict/micro"]["value"] == 0
    assert outcome["devices"] == {"cpu": 1}
    assert version["runtime_events"][0]["event"] == "cuda_oom_cpu_fallback"
    adapter.write_text("raise RuntimeError('must resume')", encoding="utf-8")
    assert benchmark.main(args) == 0
    connection = sqlite3.connect(output / "predictions.sqlite3")
    try:
        assert connection.execute("SELECT count(*) FROM predictions").fetchone() == (1,)
    finally:
        connection.close()


def _stored_page() -> benchmark.Page:
    image = Image.new("RGB", (8, 12), "white")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    data = buffer.getvalue()
    return benchmark.Page(
        id="page-one",
        document="page-one",
        dataset="persian_pixel",
        condition="page",
        image=data,
        image_sha256=benchmark.digest(data),
        text="سلام",
        size=(8, 12),
    )


class _CountingModel:
    name = "qwen3.5-2b"
    device = "cpu"

    def __init__(self) -> None:
        self.calls = 0
        self.events: list[dict[str, str]] = []

    def call(self, task: str, image: object, query: str = "") -> dict[str, str]:
        self.calls += 1
        return {"text": "سلام"}

    def close(self) -> None:
        pass


def test_execute_skips_stored_ok_and_retries_only_with_flag(tmp_path: Path) -> None:
    page = _stored_page()
    tasks = [benchmark.Task(page, "ocr")]
    db = benchmark.open_runs(tmp_path / "predictions.sqlite3", "fp1", {"seed": 17})
    try:
        model = _CountingModel()
        records = benchmark.execute(db, model, tasks, retry=False)
        assert records[tasks[0].key]["status"] == "ok"
        assert model.calls == 1
        model = _CountingModel()
        benchmark.execute(db, model, tasks, retry=False)
        assert model.calls == 0
        with db:
            db.execute(
                "UPDATE predictions SET result = ?",
                (
                    json.dumps(
                        {
                            "status": "error",
                            "error": "CUDAOutOfMemoryError: out of memory",
                            "device": "cuda",
                            "seconds": 0.1,
                            "events": [],
                        }
                    ),
                ),
            )
        model = _CountingModel()
        records = benchmark.execute(db, model, tasks, retry=False)
        assert model.calls == 0
        assert records[tasks[0].key]["status"] == "error"
        model = _CountingModel()
        records = benchmark.execute(db, model, tasks, retry=True)
        assert model.calls == 1
        assert records[tasks[0].key]["status"] == "ok"
    finally:
        db.close()


def test_open_runs_migrates_legacy_db_and_continue_tolerates_device_change(
    tmp_path: Path,
) -> None:
    path = tmp_path / "predictions.sqlite3"
    legacy = sqlite3.connect(path)
    legacy.execute("CREATE TABLE meta (fingerprint TEXT PRIMARY KEY)")
    legacy.execute("INSERT INTO meta VALUES ('old')")
    legacy.execute(
        "CREATE TABLE predictions "
        "(model TEXT, task TEXT, result TEXT NOT NULL, PRIMARY KEY (model, task))"
    )
    with legacy:
        legacy.execute("INSERT INTO predictions VALUES ('m', 't', '{}')")
    legacy.close()
    metadata = {"seed": 17, "device": "cuda", "models": ["m"]}
    with pytest.raises(ValueError, match="different run"):
        benchmark.open_runs(path, "new", metadata, continue_run=False).close()
    db = benchmark.open_runs(path, "new", metadata, continue_run=True)
    try:
        assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        rows = db.execute("SELECT fingerprint, metadata FROM meta").fetchall()
        assert rows == [("new", json.dumps(metadata, sort_keys=True))]
        assert db.execute("SELECT count(*) FROM predictions").fetchone() == (1,)
    finally:
        db.close()
    changed = {**metadata, "device": "cpu", "runner_sha256": "x"}
    with pytest.raises(ValueError, match="different run"):
        benchmark.open_runs(path, "other", changed, continue_run=False).close()
    db = benchmark.open_runs(path, "other", changed, continue_run=True)
    db.close()
    db = benchmark.open_runs(path, "other", changed, continue_run=True)
    db.close()
    registry = {**changed, "models": ["other"], "profile_sha256": "p2"}
    benchmark.open_runs(path, "third", registry, continue_run=True).close()
    blocking = {**registry, "inputs_sha256": "dataset-a"}
    with pytest.raises(ValueError, match="different run"):
        benchmark.open_runs(path, "fourth", blocking, continue_run=True).close()
    blocking = {**registry, "max_new_tokens": 8}
    with pytest.raises(ValueError, match="different run"):
        benchmark.open_runs(path, "fifth", blocking, continue_run=True).close()


def test_legacy_input_digest_is_adopted_only_with_continue(tmp_path: Path) -> None:
    path = tmp_path / "predictions.sqlite3"
    old = {"input_sha256": "legacy", "models": ["m"]}
    benchmark.open_runs(path, "fp1", old).close()
    new = {"inputs_sha256": "resolved", "models": ["m"]}
    with pytest.raises(ValueError, match="different run"):
        benchmark.open_runs(path, "fp2", new, continue_run=False).close()
    benchmark.open_runs(path, "fp2", new, continue_run=True).close()
    benchmark.open_runs(path, "fp3", new, continue_run=True).close()


def test_inputs_digest_ignores_page_order_and_tracks_content() -> None:
    first, second = _stored_page(), _stored_page()
    second.id = "page-two"
    assert benchmark.inputs_digest([first, second]) == benchmark.inputs_digest(
        [second, first]
    )
    changed = benchmark.Page(**{**first.__dict__, "text": "سلامت"})
    assert benchmark.inputs_digest([first]) != benchmark.inputs_digest([changed])


def test_verify_preflight_inputs_rejects_stale_and_accepts_matching() -> None:
    page = _stored_page()
    stale: dict[str, object] = {"inputs_sha256": "something-else"}
    with pytest.raises(ValueError, match="staged datasets differ"):
        benchmark.verify_preflight_inputs(stale, [page])
    fresh: dict[str, object] = {}
    resolved = benchmark.verify_preflight_inputs(fresh, [page])
    assert fresh["inputs_sha256"] == resolved
    assert benchmark.verify_preflight_inputs(fresh, [page]) == resolved


def test_execute_stops_after_three_identical_errors(tmp_path: Path) -> None:
    pages = []
    for index in range(6):
        page = _stored_page()
        page.id = f"page-{index}"
        page.document = f"page-{index}"
        pages.append(page)
    tasks = [benchmark.Task(page, "ocr") for page in pages]
    db = benchmark.open_runs(tmp_path / "predictions.sqlite3", "fp", {"seed": 17})

    class Broken:
        name = "qwen3.5-2b"
        device = "cpu"

        def __init__(self) -> None:
            self.calls = 0
            self.events: list[dict[str, str]] = []

        def call(self, task: str, image: object, query: str = "") -> dict[str, str]:
            self.calls += 1
            raise ModuleNotFoundError("No module named 'torch'")

        def close(self) -> None:
            pass

    try:
        model = Broken()
        records = benchmark.execute(db, model, tasks, retry=False)
        assert model.calls == 3
        assert all(record["status"] == "error" for record in records.values())
        assert sum("aborted" in record["error"] for record in records.values()) == 3
    finally:
        db.close()


def test_fail_fast_skips_only_the_failing_task_kind(tmp_path: Path) -> None:
    pages = []
    for index in range(4):
        page = _stored_page()
        page.id = page.document = f"page-{index}"
        pages.append(page)
    tasks = [benchmark.Task(page, "tokenizer", "x", "strict") for page in pages]
    tasks += [benchmark.Task(page, "ocr") for page in pages]
    db = benchmark.open_runs(tmp_path / "p.sqlite3", "fp", {"seed": 17})

    class TokenizerBroken:
        name = "paddleocr-vl"
        device = "cpu"

        def __init__(self) -> None:
            self.kinds: list[str] = []
            self.events: list[dict[str, str]] = []

        def call(self, task: str, image: object, query: str = "") -> dict[str, str]:
            self.kinds.append(task)
            if task == "tokenizer":
                raise IndexError(
                    "too many indices for array: array is 0-dimensional, but 3 were indexed"
                )
            return {"text": "سلام"}

        def close(self) -> None:
            pass

    try:
        model = TokenizerBroken()
        records = benchmark.execute(db, model, tasks, retry=False)
        assert model.kinds.count("tokenizer") == 3
        assert model.kinds.count("ocr") == 4
        assert records[tasks[-1].key]["status"] == "ok"
        aborted = [
            record
            for record in records.values()
            if record["status"] == "error" and "aborted" in record.get("error", "")
        ]
        # Three tokenizer cases ran and failed; the fourth was never attempted.
        assert len(aborted) == 1
    finally:
        db.close()


def test_fill_missing_marks_unrun_cases_for_partial_report() -> None:
    page = _stored_page()
    tasks = [benchmark.Task(page, "ocr")]
    filled = benchmark.fill_missing(tasks, {}, "cpu")
    assert filled[tasks[0].key]["status"] == "error"
    assert "interrupted" in filled[tasks[0].key]["error"]


def test_continue_flag_retries_stored_errors_end_to_end(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = tmp_path / "pixel"
    source.mkdir()
    buffer = io.BytesIO()
    Image.new("RGB", (8, 12), "white").save(buffer, format="PNG")
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "sample_type": "page",
                    "sample_id": "page-one",
                    "text": "سلام",
                    "image": {"bytes": buffer.getvalue()},
                }
            ]
        ),
        source / "page-00000.parquet",
    )
    assert (
        pilot.main(["--check", "--persian-pixel", str(source), "--sample-size", "1"]) == 0
    )
    plan = tmp_path / "preflight.json"
    plan.write_text(capsys.readouterr().out, encoding="utf-8")
    adapter = tmp_path / "adapter.py"
    adapter.write_text("raise RuntimeError('boom')\n", encoding="utf-8")
    commands = tmp_path / "commands.json"
    commands.write_text(
        json.dumps({"qwen3.5-2b": [sys.executable, str(adapter)]}), encoding="utf-8"
    )
    output = tmp_path / "result"
    args = [
        "--inputs",
        str(plan),
        "--out",
        str(output),
        "--model",
        "qwen3.5-2b",
        "--commands",
        str(commands),
        "--device",
        "cpu",
        "--offline",
    ]
    assert benchmark.main(args) == 1
    adapter.write_text(
        "import json\nprint(json.dumps({'text': 'سلام'}))\n", encoding="utf-8"
    )
    assert benchmark.main(args) == 1
    assert benchmark.main([*args, "--continue"]) == 0
    report = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    outcome = report["models"]["qwen3.5-2b"]["cohorts"]["persian_pixel/page"]
    assert outcome["counts"]["ocr/ok"] == 1
    record = json.loads(
        sqlite3.connect(output / "predictions.sqlite3")
        .execute("SELECT result FROM predictions")
        .fetchone()[0]
    )
    assert record["status"] == "ok"
