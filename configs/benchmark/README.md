# `configs/benchmark`

Versioned configuration profiles for the **benchmark** stage.

Conventions:

- One file per named profile (`<profile>.yaml`), never one mutable `default.yaml`.
- Every profile is hashed into the run manifest, so a result always names its config.
- Profiles are additive: a stage config references the profile ids it consumes.
- No secrets in this directory. Credentials come from the environment.

## Profiles

| Profile | Status | Notes |
|---|---|---|
| `benchmark_v1.yaml` | **draft** (Gate 2) | composition, conditions, splits, VQA budget for PersDocBench v1; machine-readable twin of `docs/dataset/benchmark_spec_v1.md` |
| `pilot_v1.yaml` | **pilot** | model candidates, checkpoint revisions, and metric definitions for the render review export and cached Persian Pixel pages |

Validate before use — the profile makes many mutually dependent count claims:

```bash
python scripts/validate_benchmark_config.py --check   # arithmetic/consistency only
python scripts/validate_benchmark_config.py           # also regenerates docs/dataset/count_matrix_v1.csv
```

`tests/contract/test_benchmark_config.py` enforces the same invariants in CI.

## Pilot on the runtime server

See [the workstation manual](RUN_PILOT.md) for backend setup, smoke tests,
automatic launch, and benchmark reports.

Run from the server checkout. Use the server locations of the render export and
the existing Persian Pixel cache. The render export needs `manifest.json`,
`recipes.jsonl`, `pages/`, `annotations/`, and the linked draft label export.
The Persian Pixel path can be the cache root or the folder with the
`page-*.parquet` shards.

```bash
uv sync --locked --python 3.12 --extra dev
uv run --no-sync python -m pytest tests/unit/test_benchmark_pilot.py

uv run --no-sync python -m persdocbench.evaluation.pilot --dry-run --format markdown

uv run --no-sync python -m persdocbench.evaluation.pilot --check \
  --render "$RENDER_DIR" --persian-pixel "$PERSIAN_PIXEL_DIR"

uv run --no-sync python -m persdocbench.evaluation.pilot --dry-run \
  --render "$RENDER_DIR" --persian-pixel "$PERSIAN_PIXEL_DIR" \
  --model bina-koochik --model parisaocr --model surya-2 --format markdown
```

The checker validates image checksums, dimensions, annotation schemas and
capture coverage. It counts VQA items by review status. Scored VQA requires
human-reviewed answers and the prompt-echo check.

The Persian Pixel plan selects 250 page rows from the supplied shards by
seeded hash, using `type` or `sample_type` and deduplicating by source ID. The
JSON output records the exact shard, row offset, and image and text hashes.
Save that output on the server to freeze the subset. The sampled images remain
in their original shards and are used only for OCR. Cached shard revision stays
`n/v` until it can be traced to upstream metadata.

Use `--dry-run` without dataset paths to review the roster and metric definitions
before staging the data. Each model lists its candidate tasks and upstream
revision. Pipeline components such as layout detectors still need their own
runtime pins. The dry run reads local files and emits a plan, with model loading,
inference, and scoring reserved for the benchmark run.
