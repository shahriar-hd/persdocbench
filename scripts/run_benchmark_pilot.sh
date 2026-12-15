#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

mode=preflight
render=data/render
pixel=data/persian_pixel
out=artifacts/benchmark-pilot
sample_size=250
run_pytest=true
continue_run=false
model_options=()

usage() {
  cat <<'EOF'
Usage: bash scripts/run_benchmark_pilot.sh [--preflight|--smoke|--live]
       [--render PATH] [--persian-pixel PATH] [--out PATH]
       [--sample-size N] [--skip-pytest] [--continue]
       [-- BENCHMARK_OPTIONS...]

The default runs pytest and writes the offline dataset and model plan.
--smoke runs inference on the first two source documents per dataset.
--live evaluates the complete frozen selection on one checkpoint at a time.
Pass model, device, resume, and custom adapter options after --.
Use an empty string as a dataset path to omit that dataset.

--continue resumes an interrupted smoke/live run from predictions.sqlite3
in the same --out directory: stored results are reused and stored errors
are retried. Keep the other flags (mode, datasets, models, device) the same.
EOF
}

while (($#)); do
  case "$1" in
    --preflight|--smoke|--live) mode="${1#--}"; shift ;;
    --render|--persian-pixel|--out|--sample-size)
      if (($# < 2)); then usage >&2; exit 2; fi
      case "$1" in
        --render) render="$2" ;;
        --persian-pixel) pixel="$2" ;;
        --out) out="$2" ;;
        --sample-size) sample_size="$2" ;;
      esac
      shift 2
      ;;
    --skip-pytest) run_pytest=false; shift ;;
    --continue|--resume) continue_run=true; shift ;;
    -h|--help) usage; exit 0 ;;
    --) shift; model_options=("$@"); break ;;
    *) usage >&2; exit 2 ;;
  esac
done

if [[ -z "$render" && -z "$pixel" ]]; then
  echo "Supply at least one staged dataset path." >&2
  exit 2
fi
if "$run_pytest"; then
  uv run --no-sync python -m pytest -q \
    tests/unit/test_benchmark_pilot.py tests/unit/test_benchmark_run.py
fi

mkdir -p -- "$out"
dataset_options=()
if [[ -n "$render" ]]; then dataset_options+=(--render "$render"); fi
if [[ -n "$pixel" ]]; then dataset_options+=(--persian-pixel "$pixel"); fi

temporary="$(mktemp -- "$out/.preflight.XXXXXXXX")"
trap 'if [[ -e "$temporary" ]]; then rm -f -- "$temporary"; fi' EXIT
uv run --no-sync python -m persdocbench.evaluation.pilot \
  --dry-run --sample-size "$sample_size" "${dataset_options[@]}" > "$temporary"
mv -- "$temporary" "$out/preflight.json"
printf 'Preflight report: %s\n' "$out/preflight.json"
if [[ "$mode" == preflight ]]; then exit 0; fi

smoke_options=()
if [[ "$mode" == smoke ]]; then smoke_options+=(--limit 2 --bootstrap-resamples 0); fi
continue_options=()
if [[ "$continue_run" == true ]]; then continue_options+=(--continue); fi
uv run --no-sync python -m persdocbench.evaluation.benchmark \
  --inputs "$out/preflight.json" --out "$out/$mode" \
  "${smoke_options[@]}" "${continue_options[@]}" "${model_options[@]}"
