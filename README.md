# PersDocBench

A reproducible benchmark for **Persian document AI** — page OCR, layout analysis, reading
order, table structure, document parsing (Markdown/HTML) and document understanding —
built so that reported numbers can be traced to a specific image, a specific annotation,
a specific model revision and a specific inference condition.

> **Status: pre-alpha, Gate 0.** The repository contains scaffolding only. No data has
> been generated, no model has been benchmarked. The research protocol and dataset
> specification are being developed in sequence; see the roadmap below.

---

## Why this exists

Persian document research is fragmented: resources are scattered across Arabic-script
work, evaluation protocols differ per paper, and Persian-specific normalisation is
usually unreported. Two failure modes are endemic and this project is designed against
both:

1. **Unreported normalisation.** Persian text differs on Arabic vs. Persian `ی`/`ک`,
   Persian vs. Latin digits, ZWNJ, diacritics and tatweel. A single CER figure can be
   dominated by Unicode convention rather than by misreading. This benchmark reports
   **strict and normalised scores separately**, and never silently folds a semantic
   distinction away.
2. **Synthetic-only evaluation.** A model fine-tuned on one synthetic generator can reach
   a very low CER on that generator's test split while barely improving on a different
   distribution. Evaluation therefore separates *content origin*, *render origin* and
   *capture method*, and keeps a sealed, human-annotated test set out of every training
   and tuning loop.

## Scope

| Track | Description |
|---|---|
| Text recognition | Page- and line-level OCR with strict / normalised / digit metrics |
| Layout analysis | Element detection with per-class precision/recall and mAP |
| Reading order | RTL-correct ordering, scored by normalised edit distance |
| Table structure | Cell grid with `rowspan`/`colspan`, HTML and tree-edit-distance scoring |
| Document parsing | Image → Markdown, scored structurally and textually |
| Document understanding | Extractive, multi-page and unanswerable VQA with evidence spans |

Formula and chart parsing are **deferred** beyond v1.

## Repository layout

```text
.
├── src/persdocbench/     # stage-aligned package
│   ├── common/           # ids, hashing, IO, provenance, seeding, logging
│   ├── schemas/          # typed models mirroring /schemas
│   ├── content/          # Stage C: Persian source-text generation
│   ├── rendering/        # Stage D: HTML/CSS -> raster, DOM ground truth
│   ├── augmentation/     # Stage D: capture simulation, seeded and recorded
│   ├── annotation/       # Stage E: pre-annotation, curation, adjudication
│   ├── studio/           # Stage F: Dataset Studio (PySide6)
│   ├── evaluation/       # Stage G: metrics and the shared scoring protocol
│   ├── adapters/         # Stage G/H: one adapter per model family
│   └── training/         # Stage H: LoRA/QLoRA ablations
├── schemas/              # JSON Schemas — the data contract
├── configs/              # versioned stage configurations
├── tests/                # unit / integration / data-contract
└── docs/                 # internal; not tracked in this repository
```

`docs/`, `data/`, `old/`, `skills/`, `.pi/` and `.claude/` are intentionally
**git-ignored**: they hold internal reports, research notes, third-party reference code,
agent configuration and datasets. They are not part of the published artifact.

## Data contract

One page is described by a set of co-located artifacts sharing a `page_id`:

```text
page_id/
├── image.png               immutable raster, sha256 recorded
├── page-metadata.json      content_origin x render_origin x capture_method
├── annotations.json        blocks -> lines -> spans, text_raw + text_normalized
├── table.json              cell grid with rowspan/colspan (optional)
├── document.md             parsed-document ground truth
└── render-recipe.json      template, fonts, seed, augmentation profile
```

Provenance axes are never collapsed into one label. A synthetic page captured through a
phone remains **synthetic content** with a **physical capture path**, and results are
reported cross-tabulated on both.

Every produced artifact also carries a run manifest: code commit, config hash, seed,
model revision, inference condition and input checksums. No result is reportable
without it.

## NVIDIA generation and image retrieval

Install the content extra with `uv sync --python 3.12 --extra content` and inject
`NVIDIA_API_KEY` on the machine making the requests. Use the same checkout, seed
and plan options when previewing locally and generating on a server.

```sh
# Laptop. Show a sample prompt and save the plan without making API requests.
uv run scripts/generate_content.py --count 12 --domain educational --seed 40 \
  --figure-rate 0.6 --out data/interim/gen/prompt-preview --dry-run

# Server. Run the same plan in a detached process and keep the JSONL on disk.
uv run scripts/contentd.py start --units 12 --domain educational --seed 40 \
  --figure-rate 0.6 --workers 1 --concurrency 4
uv run scripts/contentd.py status
```

Accepted JSONL includes `title` and `title_en`, ordered content blocks and
model-authored Persian VQA in `llm_questions`. Each model answer is a JSON
integer, float, boolean or short string with evidence in a printed block.
Rendering adds questions about the printed title, the actual figure count and
visually verified photo subjects. Figure blocks carry their kind,
placement, English search description, and optional printed caption. Chart data,
diagram nodes and edges, and equation LaTeX travel with their blocks. Questions
carry `machine_proposed` status pending human review. The run directory contains
worker shards, the request ledger and rejects. Use
`scripts/probe_nvidia_models.py --help` for a small model probe from your laptop.

Freeze the request plan after selecting the NVIDIA model from the probe. The
plan records each unit, the prompt digests, model order and configuration hashes.
`--from-plan` reconstructs and checks the same prompts before the client opens
a connection. Use the same checkout to replay the plan.

```sh
# Prepare the approved benchmark core plan offline.
uv run scripts/generate_content.py --profile benchmark --dry-run \
  --out data/interim/gen/benchmark-plan

# Start only when the benchmark batch has been approved.
uv run scripts/contentd.py start --from-plan data/interim/gen/benchmark-plan \
  --run-dir data/interim/gen/benchmark-generation --workers 1 --concurrency 4

# Resume that same worker directory after interruption.
uv run scripts/contentd.py start --resume --from-plan data/interim/gen/benchmark-plan \
  --run-dir data/interim/gen/benchmark-generation --workers 1 --concurrency 4
```

The worker recovers durable JSONL answers, skips completed requests and reopens
transient failures on resume. Rejections are retained for review. Inspect the
worker manifest's `unfinished` count for units that still need transport work.

For a local image pilot, pass `--rows sample.jsonl --limit 8` to
`scripts/fetch_viquae.py`. Each JSONL line contains `split` and `row` from the
pinned ViQuAE release. Use `--all` for the full licensed-image pass on the server.
The fetcher filters Commons files by documented reuse licence and stores the
source row ID, description and hash beside each bitmap.

```sh
# Server. Acquire, index and rank licensed photo candidates.
uv run scripts/fetch_viquae.py --all --out data/interim/real_images/viquae
uv run scripts/index_real_images.py build \
  --manifest data/interim/real_images/viquae --out data/interim/real_images/viquae/index.npz
uv run scripts/index_real_images.py match \
  --index data/interim/real_images/viquae/index.npz \
  --run data/interim/gen/YOUR_RUN --out data/interim/real_images/viquae/matches.json
```

Render with `scripts/render_pages.py --real-images data/interim/real_images/viquae`
and `--image-matches data/interim/real_images/viquae/matches.json`. The renderer
uses the cached rankings, reserves each source image once across the run and
records actual figure coverage in `manifest.json`. Use `--require-approved` to
limit an approved corpus run to images cleared by a curator. [ViQuAE dataset](https://huggingface.co/datasets/PaulLerner/viquae_dataset/tree/779bec48cd16da60a0f217c39cb6b57f16cbc06b)

## Training corpus preparation

`--profile training` plans 250,000 distinct source pages by default, with
training-specific IDs and additional document types. Use `--count` to set the
size of a pilot and `--dry-run` to inspect the request plan locally. Start the
server job with `contentd.py start --profile training --units N` using the same
seed and configuration. `--max-hours` controls the supervisor's time budget.
The target counts planned source pages. The accepted count depends on the
endpoint and content gates. The profile takes task coverage from KITAB-Bench.
[KITAB-Bench, arXiv:2502.14949v2](https://arxiv.org/abs/2502.14949v2)

Use `render_pages.py --jobs 4 --draft-labels` with the source run and output path.
Select the conditions needed for the corpus with `--conditions`. The renderer
writes `draft-labels.jsonl` with image paths, visible Markdown, block geometry in
PDF points and draft questions. It also exports per-image layouts in
`annotations/`, with paragraph and line text, table-cell boxes, reading order,
figures and other visible regions in the image's pixel coordinates. `--overlays`
adds a clean-page overlay for visual review. `scripts/build_render_gallery.py
--render YOUR_RENDER` links the annotations and shows questions, answers and
evidence. The render also writes `nvidia-vqa.jsonl` with the saved provider
responses and the typed questions that match the visible page. To regenerate
model questions for an existing source run, use `scripts/refresh_vqa.py --run
YOUR_RUN --layout YOUR_RENDER/draft-labels.jsonl --out REFRESHED_RUN`, then render
`REFRESHED_RUN`. Reuse the same output directory and inputs to resume a refresh.

To request longer prose after fit review, repeat the generation plan with `--expand-from
YOUR_RENDER/needs-more-text.jsonl` and a new generation output directory. Review
the accepted replacement records before merging them into the source run.

For OCR instruction tuning, use the image and exact transcription or Markdown
as an image-to-text example. For VQA, use the image and a focused question as
input and the reviewed answer as the target. Choose the base model before
converting these records to its processor and chat format. Split by source
document, template and writer before augmenting, and retain raw Persian and
normalized targets for evaluation. Training and benchmark test manifests must
be disjoint, including all image variants and near-duplicates.

## Roadmap

| Gate | Stage | Output |
|---|---|---|
| 0 | Initialisation | repository, licence, schemas, scaffolding — **done** |
| 1 | Literature review | taxonomy, metric protocol, transfer analysis, citation registry |
| 2 | Dataset specification | count matrix, split policy, annotation ontology, licence table |
| 3 | Content generation | prompt templates, model set, pilot batch |
| 4 | Rendering & augmentation | template matrix, sample gallery, capture families |
| 5 | Annotation | handbook, pre-annotation adapters, adjudication |
| 6 | Dataset Studio | browse, overlay, edit, sealed read-only mode |
| 7 | Benchmark runner | adapter interface, metrics, baseline leaderboard |
| 8 | Fine-tuning research | domain-balanced mixture, controlled ablations |
| 9 | Reporting | benchmark card, dataset card, reproducibility record |

Each gate ends in a written deliverable and an explicit review before the next begins.

## Install

Requires Python 3.11 or 3.12. Python 3.13+ currently lacks wheels for parts of the ML
stack and is not supported.

```bash
uv sync --extra dev            # core + dev tooling
uv sync --extra dev --extra render --extra content
```

## Licence

Code: [Apache-2.0](LICENSE).

Benchmark data, annotations and synthetic corpora are **not** covered by this licence and
will be released under a separate terms document once the ingredient licence audit is
complete. Nothing in this repository grants rights to redistribute third-party content.
