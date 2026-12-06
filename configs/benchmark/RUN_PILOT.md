# Run the Persian benchmark on the lab workstation

## Copy the handoff folder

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
predictions are reused from `predictions.sqlite3`. Add `--retry-errors` after
the separator to retry failed requests. Use a new output path after changing
the inputs, checkpoint list, backend configuration, or inference settings.
The live command returns a nonzero status if any requested case failed.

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
