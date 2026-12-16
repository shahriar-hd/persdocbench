# Run the Persian benchmark on the lab workstation

## Windows with Conda and Spyder

Copy `artifacts/run_benchmark_conda.py` to the workstation, open it in Spyder,
and press **F5**. This copy carries the project source and benchmark test
fixtures. It creates or reuses the `persdocbench` Conda environment, creates new
environments with Python 3.12, and installs the project and test dependencies
before running pytest. Spyder can stay in its current environment. Watch the
installation and test output in its console.

If Spyder cannot find Conda, set `CONDA_EXE` at the top of the script to its
full path, such as `r"C:\Users\you\miniconda3\Scripts\conda.exe"`. You can also
run `python run_benchmark_conda.py` from Anaconda Prompt.

The default `MODE = "tests"` uses the embedded fixtures. For the dataset check,
extract the existing handoff next to the script or set the two dataset paths
in the script. Then use:

```python
MODE = "preflight"
RENDER_DIR = r"C:\Bench\persdocbench-pilot\data\render"
PERSIAN_PIXEL_DIR = r"C:\Bench\persdocbench-pilot\data\persian_pixel"
```

Persian Pixel needs only the staged `page-00006.parquet` shard for the
250-page OCR sample. The preflight report goes to
`artifacts/benchmark-pilot/preflight.json` beside the launcher by default.

For inference, install the chosen model backend into `persdocbench` from
Anaconda Prompt. For example, after installing the workstation's PyTorch build:

```bat
conda run -n persdocbench python -m pip install "transformers>=5.23" huggingface-hub
```

Set `MODE = "smoke"` or `MODE = "live"` and use
`BENCHMARK_ARGS = ["--model", "qwen3.5-2b"]` to select a model. Model runtimes
must have Windows-compatible dependencies.

### If the session is interrupted (resume with `--continue`)

Predictions are stored per case in `predictions.sqlite3` (SQLite WAL,
`synchronous=FULL`), so a broken session, closed Spyder/terminal, or a
workstation restart loses at most the case that was running. Pressing
Ctrl-C (or SIGTERM) also writes a partial `metrics.json`/`benchmark.md`
with the interrupted model flagged `"interrupted": true`; unrun cases are
counted as errors labelled `interrupted: case not run`.

To continue from where the run stopped, keep `MODE`, `OUTPUT_DIR`, and
`BENCHMARK_ARGS` unchanged, set `RESUME = True` at the top of the script
(or add `"--continue"` to `BENCHMARK_ARGS`), and run it again. Stored
successful predictions are reused without being recomputed, stored errors
(including CUDA OOM failures) are retried, and only the remaining cases
run. `--resume` is an alias. Without `--continue`, rerunning with the same
arguments still reuses stored successes but keeps stored errors.

`--continue` also tolerates a changed runner code version, `--device`,
`--seed`, `--offline` flag, or model registry/profile (for example after
adding a checkpoint to `pilot_v1.yaml`); it prints which settings changed.
It identifies the dataset by a digest of the resolved pages, not by the
preflight file, so regenerating the preflight with the same data does not
break a resume. Changing the staged data or adding a VQA review set
changes that digest: the run then refuses (as it does for changed backend
commands, limit, or generation settings) with
`This output directory belongs to a different run` or
`The staged datasets differ from the preflight`, naming the changed
settings. A resume of a pre-digest run adopts its stored preflight hash
unchanged; it cannot re-verify the data, so only do that when the datasets
are the same.

For a long run, prefer running from a terminal that survives Spyder
restarts, e.g. `python run_benchmark_conda.py` from Anaconda Prompt, or
nohup/screen/tmux on Linux. The shell launcher accepts the same flag:
`bash scripts/run_benchmark_pilot.sh --live --continue --out <same dir> -- ...`.

## Linux with Bash

Copy the entire `persdocbench-pilot-*` folder to the workstation. It contains
the benchmark code, tests, and existing datasets in the locations expected by
the launcher. Where you already staged the datasets, you can use those paths
with `--render` and `--persian-pixel`. The render needs its manifest, recipes,
draft labels, annotation sidecars, and images. Persian Pixel uses the existing
`page-*.parquet` shards. Keep the handoff folder and its outputs private.

On the workstation, open a shell in the copied folder and install the locked
Python 3.12 environment with `uv`.

```bash
uv sync --locked --python 3.12 --extra dev
bash scripts/run_benchmark_pilot.sh --preflight
```

Preflight runs the pytest fixtures and validates the staged exports. It emits
`artifacts/benchmark-pilot/preflight.json` with the selected Persian Pixel page
rows, their hashes, the planned models, and the metric units. The default is
250 unique Persian Pixel pages. Selection uses the supplied shard population.

## Install a model backend

Install only the backend for the next model. Use the workstation's CUDA build
of PyTorch or PaddlePaddle when you want GPU inference. Keep package versions
with the results. `uv run --no-sync` uses the resulting environment.

| Checkpoint IDs | Workstation packages and runtime |
| --- | --- |
| `bina-koochik` | PyTorch, Transformers, Hugging Face Hub, and the dependencies in the pinned checkpoint's `requirements.txt`. It runs the publisher's `layout-v2` policy with the pinned recognition checkpoint. That policy handles page cropping without the separate table helper. |
| `parisaocr` | Install the publisher's `parisaocr` package. This adapter uses its printed-text pipeline. Record the package version and detector and recognizer assets alongside the run. |
| `surya-2` | Install a `surya-ocr` release exposing `SuryaInferenceManager` and `RecognitionPredictor`. The runner sets the pinned local recognition checkpoint and uses the documented full-page mode. Generated regions supply reading order. |
| `paddleocr-vl` | Install a compatible PaddlePaddle CPU or GPU wheel and `paddleocr[doc-parser]`. The adapter selects pipeline version `v1` with the pinned recognition checkpoint. Record the pipeline and auxiliary layout checkpoint used. |
| `qwen3.5-0.8b`, `qwen3.5-2b`, `qwen3.5-4b`, `nuqta`, `xiaomi-ocr-0`, `glm-ocr` | Install PyTorch, Transformers with the relevant model architecture, and Hugging Face Hub. Use Transformers 5.23 or later to start. GLM's built-in path tests direct text recognition. |
| `ocria-nano-1.5` | `uv pip install liteparse`, then `lit models pull ocria-nano` once (about 60 MB of ONNX models). Pure CPU; the runner passes `--device cpu` for it. Layout and tables come from LayoutNet blocks, which carry no confidence, so layout AP is not scored. |
| `ketab-ocr` | `uv pip install ketab-ocr` (ONNX Runtime, no PyTorch or Paddle). Pure CPU. Reads printed Persian text lines; the runner splits each page with the bundled line finder. OCR only. |
| Other registered checkpoints | Supply a publisher-runtime adapter with `--commands`. Baseer stays held until the original checkpoint is available. |

For example, after installing the workstation's PyTorch build:

```bash
uv pip install 'transformers>=5.23' huggingface-hub
bash scripts/run_benchmark_pilot.sh --smoke -- --model qwen3.5-2b
```

The shell launcher runs the tests and preflight before inference. A smoke run
uses at most two source documents per dataset, including every capture for each
chosen render document. Models run sequentially. A transient load or download
failure gets one retry. CUDA out-of-memory errors during load or inference
unload the model and retry the affected request on CPU. Later requests for
that model stay on CPU for the rest of that process. Other errors appear in
the report and the runner proceeds to the next request or model.

`--offline` requires cached Hugging Face snapshots. For packages that manage
their own weight downloads, stage their caches separately and use the
workstation's network policy for a fully offline run.

## Run the full selection

```bash
bash scripts/run_benchmark_pilot.sh --live --out artifacts/qwen35-2b \
  -- --model qwen3.5-2b --device auto

bash scripts/run_benchmark_pilot.sh --live --out artifacts/ocr-pilot \
  -- --model bina-koochik --model parisaocr --model surya-2
```

Use the same arguments and output path to resume. Existing successful
predictions are reused from `predictions.sqlite3`. Add `--continue` (alias
`--resume`) to retry stored errors as well and to tolerate runner-code,
device, seed, or offline changes after an interruption; see "If the
session is interrupted" above. Add `--retry-errors` alone to retry failed
requests without the other `--continue` behaviour. Use a new output path
after changing the inputs, checkpoint list, backend configuration, or
inference settings (other than device/seed/offline). The live command
returns a nonzero status if any requested case failed (130 if interrupted).

- `preflight.json` records the frozen dataset checks and model plan.
- `live/predictions.sqlite3` stores individual outputs, device and timing.
- `live/metrics.json` includes scores, confidence intervals, capture and domain
  strata, degradation deltas, error counts, and the provenance of the run.
- `live/benchmark.md` gives the model comparison.

The score report carries strict and Persian L2 text results. It reports
successful-case scores and coverage for incomplete runs. Layout mAP requires
detection confidence. Reading order uses label and IoU matching. The project
Markdown score requires a predicted region sequence; the KITAB-form score is
available from page Markdown alone. Table distance compares canonical row and
cell trees, retaining headers and spans. chrF3 ignores paragraph boundaries
and whitespace. P2 is outside the available render. For VQA, pass
`--vqa-approvals` with a JSONL of question IDs, question hashes from
`persdocbench.evaluation.benchmark_data.question_digest`, reviewer identifiers,
`review_status` of `human_reviewed` or `adjudicated`, and
`prompt_echo_passed: true` from the completed audit.

## Use a publisher-specific runtime

Create a JSON file mapping the pilot model ID to the executable and its
arguments. Use absolute paths if it has its own environment.

```json
{
  "ocria-nano-1": ["/path/to/runtime/python", "/path/to/ocria_adapter.py"]
}
```

Run with `-- --model ocria-nano-1 --commands /path/to/backends.json`. The
command receives a JSON object on stdin with `task`, `image` (a temporary PNG
path), `query`, `device`, `checkpoint`, `revision`, and `offline`. Print one
JSON object to stdout. Send logs and errors to stderr.

| Task | Output fields |
| --- | --- |
| `ocr` | `text` is the page transcription |
| `tokenizer` | `tokens` is the token count and `decoded` the round-trip text |
| `parse` | `markdown` is the structured transcription, `regions` is the reading-order list, and `layout` is the list of scored detections. Return the fields the model supports. |
| `vqa` | `text` is the answer and `calendar` can carry `jalali` or `gregorian` |

Regions use ontology `type` and pixel `bbox` as `[x0,y0,x1,y1]`, with
`score` in the unit interval for layout detections. Generation backends can
mark `truncated: true`. For CUDA exhaustion, exit nonzero and include
`CUDA out of memory` in stderr so the launcher can invoke the same command
with a CPU request. The external adapter must honor that device setting.
