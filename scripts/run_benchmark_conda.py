"""Create the lab workstation's Conda environment and run the Persian pilot."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

# Edit these settings before running the file in Spyder.
MODE = "tests"  # tests, preflight, smoke, or live
CONDA_EXE: str | None = None  # For example, r"C:\Users\you\miniconda3\Scripts\conda.exe".
PROJECT_ROOT: str | None = None  # The artifact copy carries its own project source.
RENDER_DIR: str | None = None  # For example, r"C:\Bench\pilot\data\render".
PERSIAN_PIXEL_DIR: str | None = None  # The directory containing page-00006.parquet.
OUTPUT_DIR: str | None = None
SAMPLE_SIZE = 250
RESUME = False  # True: pass --continue so an interrupted live/smoke run resumes
# from predictions.sqlite3 in the same OUTPUT_DIR/MODE folder.
BENCHMARK_ARGS: list[
    str
] = []  # For example, ["--model", "qwen3.5-2b", "--device", "cpu"].

ENV_NAME = "persdocbench"
PYTHON_VERSION = "3.12"
TEST_FILES = (
    "tests/unit/test_benchmark_pilot.py",
    "tests/unit/test_benchmark_run.py",
)
_BUNDLED_PROJECT: str | None = None


def find_conda() -> str:
    if CONDA_EXE is not None:
        configured = Path(CONDA_EXE).expanduser()
        if configured.is_file():
            return str(configured.resolve())
        raise ValueError(f"CONDA_EXE does not point to a file: {configured}")

    inherited = os.environ.get("CONDA_EXE")
    if inherited and Path(inherited).is_file():
        return inherited
    name = "conda.exe" if os.name == "nt" else "conda"
    discovered = shutil.which(name)
    if discovered:
        return discovered

    prefix = Path(sys.prefix)
    roots = [prefix, Path(sys.base_prefix)]
    if prefix.parent.name.lower() == "envs":
        roots.append(prefix.parent.parent)
    locations = [Path.home()]
    locations.extend(
        Path(location)
        for variable in ("LOCALAPPDATA", "ProgramData")
        if (location := os.environ.get(variable))
    )
    roots.extend(
        location / distribution
        for location in locations
        for distribution in ("miniconda3", "anaconda3", "miniforge3")
    )
    directory = "Scripts" if os.name == "nt" else "bin"
    for root in roots:
        candidate = root / directory / name
        if candidate.is_file():
            return str(candidate)
    raise ValueError(
        "Conda could not be found. Set CONDA_EXE at the top of this file to the "
        "full path of conda.exe, or launch Spyder from your Conda prompt."
    )


def is_project(path: Path) -> bool:
    return all(
        (path / name).is_file()
        for name in (
            "pyproject.toml",
            "configs/benchmark/pilot_v1.yaml",
            "schemas/annotations.schema.json",
            "src/persdocbench/evaluation/benchmark.py",
            *TEST_FILES,
        )
    )


def project_source(script_dir: Path) -> Path:
    if PROJECT_ROOT is not None:
        path = Path(PROJECT_ROOT).expanduser().resolve()
        if not is_project(path):
            raise ValueError(f"PROJECT_ROOT must point to the benchmark checkout: {path}")
        return path

    if _BUNDLED_PROJECT is not None:
        payload = base64.b64decode(_BUNDLED_PROJECT, validate=True)
        version = hashlib.sha256(payload).hexdigest()[:12]
        project = script_dir / f"persdocbench-source-{version}"
        if not is_project(project):
            with tempfile.TemporaryDirectory(
                prefix=".persdocbench-", dir=script_dir
            ) as work:
                staged = Path(work) / "source"
                with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                    archive.extractall(staged)
                if not is_project(staged):
                    raise ValueError("The embedded project source is incomplete")
                try:
                    staged.rename(project)
                except FileExistsError:
                    if not is_project(project):
                        raise ValueError(
                            f"An incomplete source folder exists at {project}. "
                            "Move it aside and rerun the launcher."
                        ) from None
        return project

    for root in (script_dir, script_dir.parent, Path.cwd()):
        if is_project(root):
            return root
    raise ValueError(
        "Set PROJECT_ROOT to the benchmark checkout or use the bundled file from artifacts/."
    )


def stream(command: list[str], cwd: Path, env: dict[str, str]) -> None:
    with subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    ) as process:
        assert process.stdout is not None
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
            status = process.wait()
        except KeyboardInterrupt:
            process.terminate()
            raise
    if status:
        raise subprocess.CalledProcessError(status, command)


def capture(command: list[str], cwd: Path, env: dict[str, str]) -> str:
    result = subprocess.run(
        command,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.stderr:
        print(result.stderr, file=sys.stderr, end="")
    if result.returncode:
        print(result.stdout, end="", flush=True)
        result.check_returncode()
    return result.stdout


def prepare_environment(conda: str, project: Path, env: dict[str, str]) -> list[str]:
    installed = json.loads(capture([conda, "env", "list", "--json"], project, env))
    if not any(
        Path(path).name.casefold() == ENV_NAME.casefold() for path in installed["envs"]
    ):
        print(
            f"Creating Conda environment {ENV_NAME} with Python {PYTHON_VERSION}.",
            flush=True,
        )
        stream(
            [
                conda,
                "create",
                "--yes",
                "--name",
                ENV_NAME,
                f"python={PYTHON_VERSION}",
                "pip",
            ],
            project,
            env,
        )
    python = [
        conda,
        "run",
        "--no-capture-output",
        "--name",
        ENV_NAME,
        "python",
        "-I",
        "-X",
        "utf8",
    ]
    probe = "import json, sys; print(json.dumps(list(sys.version_info[:2])))"
    version = json.loads(capture([*python, "-c", probe], project, env))
    if version not in ([3, 11], [3, 12]):
        raise ValueError(
            f"Conda environment {ENV_NAME} has Python {'.'.join(map(str, version))}. "
            f"The benchmark supports Python 3.11 and 3.12. One option is "
            f"'conda install -n {ENV_NAME} python={PYTHON_VERSION} pip'."
        )
    stream(
        [
            *python,
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "-e",
            ".[dev,benchmark]",
        ],
        project,
        env,
    )
    return python


def dataset_options(script_dir: Path, project: Path) -> list[str]:
    handoffs = script_dir.glob("persdocbench-pilot-*")
    roots = [script_dir, script_dir.parent, project, Path.cwd(), *sorted(handoffs)]
    options: list[str] = []
    for flag, setting, configured, relative in (
        ("--render", "RENDER_DIR", RENDER_DIR, "data/render"),
        ("--persian-pixel", "PERSIAN_PIXEL_DIR", PERSIAN_PIXEL_DIR, "data/persian_pixel"),
    ):
        if configured == "":
            continue
        candidates = (
            [Path(configured).expanduser()]
            if configured is not None
            else [root / relative for root in roots]
        )
        directory = next((path for path in candidates if path.is_dir()), None)
        if directory is None:
            raise ValueError(
                f"Dataset folder for {flag} was not found. Set {setting} to the extracted "
                "handoff folder for that dataset, or set it to an empty string to omit it."
            )
        options.extend((flag, str(directory.resolve())))
    if not options:
        raise ValueError("Supply a dataset directory for preflight, smoke, or live mode.")
    return options


def save_plan(output: Path, plan: str) -> Path:
    json.loads(plan)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "preflight.json"
    with tempfile.TemporaryDirectory(prefix=".preflight-", dir=output) as work:
        staged = Path(work) / path.name
        with staged.open("w", encoding="utf-8", newline="\n") as stream_file:
            stream_file.write(plan)
        staged.replace(path)
    return path


# Model ID prefix -> import module and the pip extra that provides it.
MODEL_REQUIREMENTS: tuple[tuple[str, str, str], ...] = (
    ("bina-koochik", "transformers", "benchmark"),
    ("qwen3.5-", "transformers", "benchmark"),
    ("nuqta", "transformers", "benchmark"),
    ("xiaomi-ocr-0", "transformers", "benchmark"),
    ("glm-ocr", "transformers", "benchmark"),
    ("parisaocr", "parisaocr", "parisaocr"),
    ("surya-2", "surya", "surya-ocr"),
    ("paddleocr-vl", "paddleocr", "paddleocr[doc-parser]"),
    ("ocria-nano-", "liteparse", "liteparse"),
    ("ketab-ocr", "ketab_ocr", "ketab-ocr"),
)


def parse_models(arguments: list[str]) -> list[str]:
    models: list[str] = []
    for index, token in enumerate(arguments):
        if token == "--model" and index + 1 < len(arguments):
            models.append(arguments[index + 1])
        elif token.startswith("--model="):
            models.append(token.split("=", 1)[1])
    if "--phase" in arguments or any(t.startswith("--phase=") for t in arguments):
        return []
    return models or ["bina-koochik", "parisaocr", "surya-2", "paddleocr-vl", "qwen3.5-2b"]


def missing_models(python: list[str], project: Path, env: dict[str, str]) -> list[str]:
    """Report registered models whose runtime cannot import, before inference."""
    probe = (
        "import importlib.util, json, sys; "
        "print(json.dumps({m: importlib.util.find_spec(m) is not None "
        "for m in sys.argv[1:]}))"
    )
    modules = sorted({module for _, module, _ in MODEL_REQUIREMENTS})
    available = json.loads(capture([*python, "-c", probe, *modules], project, env))
    problems = []
    for model in parse_models(BENCHMARK_ARGS):
        for prefix, module, extra in MODEL_REQUIREMENTS:
            if model == prefix or (prefix.endswith("-") and model.startswith(prefix)):
                if not available.get(module):
                    problems.append(f"  {model}: {module} missing (pip install '{extra}')")
                break
    return problems


def output_dir(project: Path) -> Path:
    if OUTPUT_DIR is not None:
        return Path(OUTPUT_DIR).expanduser().resolve()
    return project / "artifacts" / "benchmark-pilot"


def find_project() -> Path:
    return project_source(Path(__file__).resolve().parent)


def main() -> int:
    if MODE not in {"tests", "preflight", "smoke", "live"}:
        raise ValueError("MODE must be tests, preflight, smoke, or live.")
    script_dir = Path(__file__).resolve().parent
    conda = find_conda()
    project = project_source(script_dir)
    print(f"Conda: {conda}\nBenchmark source: {project}", flush=True)
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    python = prepare_environment(conda, project, env)
    stream([*python, "-m", "pytest", "-q", *TEST_FILES], project, env)
    if MODE == "tests":
        return 0

    datasets = dataset_options(script_dir, project)
    output = output_dir(project)
    command = [
        *python,
        "-m",
        "persdocbench.evaluation.pilot",
        "--dry-run",
        "--sample-size",
        str(SAMPLE_SIZE),
        *datasets,
    ]
    path = save_plan(output, capture(command, project, env))
    print(f"Preflight report: {path}", flush=True)
    if MODE in {"smoke", "live"}:
        problems = missing_models(python, project, env)
        if problems:
            print(
                "These selected models cannot import their runtime; install the "
                "listed packages, then rerun:\n" + "\n".join(problems),
                file=sys.stderr,
                flush=True,
            )
            if MODE == "live":
                raise ValueError(
                    "Refusing a live run with missing model runtimes (see above)."
                )
        limit = ["--limit", "2", "--bootstrap-resamples", "0"] if MODE == "smoke" else []
        resume = (
            ["--continue"]
            if RESUME
            and "--continue" not in BENCHMARK_ARGS
            and "--resume" not in BENCHMARK_ARGS
            else []
        )
        stream(
            [
                *python,
                "-m",
                "persdocbench.evaluation.benchmark",
                "--inputs",
                str(path),
                "--out",
                str(output / MODE),
                *limit,
                *resume,
                *BENCHMARK_ARGS,
            ],
            project,
            env,
        )
    return 0


if __name__ == "__main__":
    try:
        status = main()
    except subprocess.CalledProcessError as exc:
        if exc.returncode == 1:
            print(
                "The benchmark finished, but some cases failed (see the "
                "per-model breakdown above). This is a result, not a crash: "
                f"inspect {output_dir(find_project()) / MODE / 'metrics.json'} "
                "and rerun "
                "with RESUME = True to retry only the failed cases.",
                file=sys.stderr,
            )
        else:
            print(
                f"Benchmark command exited with status {exc.returncode}.",
                file=sys.stderr,
            )
        status = exc.returncode
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        print(f"Benchmark setup failed: {exc}", file=sys.stderr)
        status = 1
    if status:
        raise SystemExit(status)
