"""Run one checkpoint at a time and score the frozen Persian pilot."""

from __future__ import annotations

import argparse
import contextlib
import importlib.metadata
import json
import platform
import signal
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import yaml  # type: ignore[import-untyped]

from persdocbench.adapters.benchmark import CALENDAR_REQUEST, RecoveringModel, Unavailable

from .benchmark_data import (
    Page,
    digest,
    persian_pixel_pages,
    question_digest,
    render_pages,
)
from .layout_metrics import Detections, reading_order, regions, spatial_nms
from .pilot_data import file_sha256, read_object
from .table_metrics import (
    markdown_metrics,
    markdown_tables,
    sidecar_tables,
    table_metrics,
)
from .text_metrics import (
    VARIANTS,
    Contribution,
    normalize,
    ocr_metrics,
    tokenizer_metrics,
    vqa_metrics,
)


@dataclass(frozen=True)
class Task:
    page: Page
    kind: str
    query: str = ""
    variant: str = ""
    question: dict[str, Any] | None = None

    @property
    def key(self) -> str:
        return json.dumps(
            [
                self.page.dataset,
                self.page.id,
                self.kind,
                self.variant,
                self.question["question_id"] if self.question else "",
            ]
        )


def tasks_for(pages: list[Page], supported: list[str]) -> list[Task]:
    tasks = []
    for page in pages:
        if "ocr" in supported:
            tasks.append(Task(page, "ocr"))
        if page.dataset != "render":
            continue
        if page.condition == "P0" and "tokenizer" in supported:
            tasks.extend(
                Task(page, "tokenizer", normalize(page.text, variant), variant)
                for variant in VARIANTS
            )
        if any(
            name in supported for name in ("markdown", "layout", "reading_order", "table")
        ):
            tasks.append(Task(page, "parse"))
        if "vqa" in supported:
            tasks.extend(
                Task(
                    page,
                    "vqa",
                    item["question"] + (CALENDAR_REQUEST if item.get("calendar") else ""),
                    question=item,
                )
                for item in page.questions
            )
    return tasks


def score_task(
    task: Task, prediction: dict[str, Any]
) -> tuple[dict[str, Contribution], Detections]:
    page = task.page
    if task.kind == "ocr":
        return ocr_metrics(page.text, prediction["text"]), []
    if task.kind == "tokenizer":
        return tokenizer_metrics(
            task.query, prediction["tokens"], prediction["decoded"], task.variant
        ), []
    if task.question is not None:
        return vqa_metrics(
            task.question, prediction["text"], prediction.get("calendar")
        ), []
    output = {}
    detections = []
    references = regions(page.annotation["blocks"], page.size)
    if "layout" in prediction:
        modeled = regions(prediction["layout"], page.size)
        if any(region.score is None for region in modeled):
            raise ValueError("Layout AP requires numeric detection scores")
        detections.append((references, spatial_nms(modeled)))
    order_error = None
    if "regions" in prediction:
        order = reading_order(
            references, spatial_nms(regions(prediction["regions"], page.size))
        )
        order_error = order["order_edit/macro"][0]
        output.update(order)
    if "markdown" in prediction:
        markup = prediction["markdown"]
        ref_tables = sidecar_tables(page.annotation.get("tables", []))
        pred_tables, _, malformed = markdown_tables(markup)
        if ref_tables or pred_tables or malformed:
            output.update(table_metrics(ref_tables, pred_tables, malformed))
        if page.markdown is not None:
            output.update(markdown_metrics(page.markdown, markup, order_error))
    if not output and not detections:
        raise Unavailable("The adapter returned no scoreable document structure")
    return output, detections


# These settings change how a run is executed or reported, not which cases and
# references are scored, so --continue may adopt them without re-running rows.
VOLATILE_METADATA = {
    "runner_sha256",
    "device",
    "offline",
    "seed",
    "models",
    "profile_sha256",
}
LEGACY_DATASET_KEYS = {"input_sha256", "inputs_sha256"}


def open_runs(
    path: Path,
    fingerprint: str,
    metadata: dict[str, Any] | None = None,
    continue_run: bool = False,
) -> sqlite3.Connection:
    db = sqlite3.connect(path, timeout=30)
    db.execute("PRAGMA journal_mode=WAL").fetchone()
    db.execute("PRAGMA busy_timeout=30000")
    mismatch: ValueError | None = None
    try:
        with db:
            db.execute("PRAGMA synchronous=FULL")
            db.execute(
                "CREATE TABLE IF NOT EXISTS meta "
                "(fingerprint TEXT PRIMARY KEY, metadata TEXT)"
            )
            columns = [row[1] for row in db.execute("PRAGMA table_info(meta)")]
            if "metadata" not in columns:
                db.execute("ALTER TABLE meta ADD COLUMN metadata TEXT")
            db.execute(
                "CREATE TABLE IF NOT EXISTS predictions "
                "(model TEXT, task TEXT, result TEXT NOT NULL, "
                "PRIMARY KEY (model, task))"
            )
            old = db.execute("SELECT fingerprint, metadata FROM meta").fetchone()
            encoded = json.dumps(metadata, sort_keys=True) if metadata else None
            if old is None:
                db.execute("INSERT INTO meta VALUES (?, ?)", (fingerprint, encoded))
            elif old[0] != fingerprint:
                previous = json.loads(old[1]) if old[1] else {}
                changed = sorted(
                    key
                    for key in set(previous) | set(metadata or {})
                    if previous.get(key) != (metadata or {}).get(key)
                )
                legacy = set(changed) & LEGACY_DATASET_KEYS
                adopted = False
                if (
                    continue_run
                    and metadata
                    and "input_sha256" in previous
                    and "inputs_sha256" not in previous
                    and legacy
                ):
                    changed = [key for key in changed if key not in LEGACY_DATASET_KEYS]
                    adopted = True
                    print(
                        "Upgrading a pre-inputs-digest run: the stored "
                        "preflight hash is adopted as the dataset baseline. "
                        "It cannot be re-verified, so confirm the inputs are "
                        "the same as the interrupted run.",
                        file=sys.stderr,
                        flush=True,
                    )
                pre_upgrade = continue_run and not old[1] and bool(metadata)
                if pre_upgrade:
                    adopted = True
                    print(
                        "Resuming a pre-upgrade run: the stored fingerprint "
                        "predates recorded metadata and is adopted as the new "
                        "baseline.",
                        file=sys.stderr,
                        flush=True,
                    )
                resumable = continue_run and (
                    adopted or not changed or set(changed) <= VOLATILE_METADATA
                )
                if not resumable:
                    detail = f" (changed: {', '.join(changed)})" if changed else ""
                    mismatch = ValueError(
                        "This output directory belongs to a different run"
                        f"{detail}. Use a new --out directory, or rerun "
                        "with --continue to resume when only the runner "
                        "code, device, seed, offline settings, or the model "
                        "registry changed."
                    )
                elif changed and not adopted:
                    print(
                        "Resuming with changed setting(s): "
                        + ", ".join(changed)
                        + "; stored predictions are reused.",
                        file=sys.stderr,
                        flush=True,
                    )
                if resumable:
                    db.execute(
                        "UPDATE meta SET fingerprint = ?, metadata = ?",
                        (fingerprint, encoded),
                    )
    except Exception:
        db.close()
        raise
    if mismatch is not None:
        db.close()
        raise mismatch
    return db


def fill_missing(
    tasks: list[Task], records: dict[str, dict[str, Any]], device: str
) -> dict[str, dict[str, Any]]:
    completed = dict(records)
    for task in tasks:
        completed.setdefault(
            task.key,
            {
                "status": "error",
                "error": "interrupted: case not run (session stopped)",
                "device": device,
                "seconds": 0.0,
                "events": [],
            },
        )
    return completed


def inputs_digest(pages: list[Page]) -> str:
    """Hash the resolved dataset, so registry-only changes stay resumable."""
    rows = [
        [
            page.dataset,
            page.id,
            page.condition,
            page.image_sha256,
            digest(page.text.encode("utf-8")),
            digest(json.dumps(page.annotation, sort_keys=True).encode("utf-8")),
            page.markdown,
            [
                [question.get("question_id"), question_digest(question)]
                for question in page.questions
            ],
            list(page.strata),
        ]
        for page in pages
    ]
    # Page order follows the limit/selection, which is recorded separately.
    return digest(json.dumps(sorted(rows), sort_keys=True).encode("utf-8"))


def verify_preflight_inputs(inputs: dict[str, Any], pages: list[Page]) -> str:
    """Bind the run to the resolved pages, and reject a stale preflight."""
    resolved = inputs_digest(pages)
    stored = inputs.get("inputs_sha256")
    if stored is not None and stored != resolved:
        raise ValueError(
            "The staged datasets differ from the preflight (inputs_sha256). "
            "Rerun the preflight with these dataset directories, or pass a "
            "preflight that matches them."
        )
    inputs["inputs_sha256"] = resolved
    return resolved


FATAL_ERRORS = (
    "ModuleNotFoundError",
    "ImportError",
    "OSError: [Errno 2]",
    "No such file or directory",
    "CUDA out of memory",
    "HfHubHTTPError",
)


def fatal_error(message: str) -> bool:
    """A missing runtime or weight means every remaining case will also fail."""
    return any(marker in message for marker in FATAL_ERRORS)


def call_task(model: RecoveringModel, task: Task) -> dict[str, Any]:
    start = time.monotonic()
    event_index = len(model.events)
    try:
        if task.kind == "tokenizer":
            prediction = model.call(task.kind, None, task.query)
        else:
            with task.page.open_image() as image:
                prediction = model.call(task.kind, image, task.query)
        result = {"status": "ok", "prediction": prediction}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as exc:
        result = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    return {
        **result,
        "device": model.device,
        "seconds": time.monotonic() - start,
        "events": model.events[event_index:],
    }


def execute(
    db: sqlite3.Connection,
    model: RecoveringModel,
    tasks: list[Task],
    retry: bool,
) -> dict[str, dict[str, Any]]:
    current = {
        key: json.loads(result)
        for key, result in db.execute(
            "SELECT task, result FROM predictions WHERE model = ?", (model.name,)
        )
    }
    task_keys = {task.key for task in tasks}
    stored = {key: value for key, value in current.items() if key in task_keys}
    reusable = sum(1 for value in stored.values() if not retry or value["status"] == "ok")
    if stored:
        print(
            f"{model.name}: resuming with {reusable}/{len(tasks)} stored "
            f"results, {len(tasks) - reusable} cases left "
            f"({len(stored) - reusable} stored errors will be "
            f"{'retried' if retry else 'kept'}).",
            file=sys.stderr,
            flush=True,
        )
    reported: set[str] = set()
    streaks: dict[str, tuple[str, int]] = {}
    skipped: set[str] = set()
    aborted_any = False
    fatal = False
    try:
        for index, task in enumerate(tasks, 1):
            key = task.key
            if key in current and (not retry or current[key]["status"] == "ok"):
                continue
            if key in skipped:
                continue
            value = call_task(model, task)
            with db:
                db.execute(
                    "INSERT OR REPLACE INTO predictions VALUES (?, ?, ?)",
                    (model.name, key, json.dumps(value, ensure_ascii=False)),
                )
            current[key] = value
            if value["status"] == "error":
                error = value["error"]
                previous, count = streaks.get(task.kind, (None, 0))
                count = count + 1 if error == previous else 1
                streaks[task.kind] = (error, count)
                if task.kind not in reported:
                    print(
                        f"{model.name} {task.kind} failed: {error}",
                        file=sys.stderr,
                        flush=True,
                    )
                    reported.add(task.kind)
                if count >= 3:
                    message = f"aborted after 3 identical failures: {error}"
                    print(
                        f"{model.name} {task.kind}: {message}",
                        file=sys.stderr,
                        flush=True,
                    )
                    fatal = fatal_error(error)
                    kinds = {item.kind for item in tasks} if fatal else {task.kind}
                    for remaining in tasks[index:]:
                        if remaining.kind not in kinds:
                            continue
                        current[remaining.key] = {
                            "status": "error",
                            "error": message,
                            "device": model.device,
                            "seconds": 0.0,
                            "events": [],
                        }
                        skipped.add(remaining.key)
                    aborted_any = True
                    if fatal:
                        print(
                            "The backend is not installed or cannot run on this "
                            "machine; remaining cases for the model were not "
                            "attempted.",
                            file=sys.stderr,
                            flush=True,
                        )
                        break
            else:
                streaks[task.kind] = (None, 0)
            if index % 50 == 0 or index == len(tasks):
                print(
                    f"{model.name} {index}/{len(tasks)} cases",
                    file=sys.stderr,
                    flush=True,
                )
    finally:
        model.close()
    if aborted_any:
        print(
            f"{model.name}: some cases were not attempted; rerun with "
            "--continue after fixing the backend to finish them.",
            file=sys.stderr,
            flush=True,
        )
    return current


class Bucket:
    def __init__(self) -> None:
        self.counts: Counter[str] = Counter()
        self.metrics: dict[str, dict[str, list[Contribution]]] = defaultdict(
            lambda: defaultdict(list)
        )
        self.detections: dict[str, Detections] = defaultdict(list)
        self.errors: Counter[str] = Counter()
        self.devices: Counter[str] = Counter()

    def add(
        self,
        task: Task,
        record: dict[str, Any],
        metrics: dict[str, Contribution],
        detections: Detections,
    ) -> None:
        kind = task.kind
        self.counts[f"{kind}/planned"] += 1
        self.counts[f"{kind}/{record['status']}"] += 1
        self.devices[record["device"]] += 1
        if record.get("error"):
            self.errors[record["error"]] += 1
        if record.get("prediction", {}).get("truncated"):
            self.counts[f"{kind}/truncated"] += 1
        for key, contribution in metrics.items():
            self.metrics[key][task.page.document].append(contribution)
            if task.kind == "vqa" and key.startswith(("ANLS/", "exact_match/")):
                self.metrics[key.replace("/micro", "/macro")][task.page.document].append(
                    contribution
                )
        if detections:
            self.detections[task.page.document].extend(detections)


def intervals(
    documents: dict[str, list[Contribution]],
    seed: int,
    resamples: int,
    *,
    document_average: bool,
) -> dict[str, Any] | None:
    pairs = []
    for name in sorted(documents):
        items = documents[name]
        numerator, denominator = (
            sum(pair[0] for pair in items),
            sum(pair[1] for pair in items),
        )
        if denominator:
            pairs.append(
                (numerator / denominator, 1)
                if document_average
                else (numerator, denominator)
            )
    if not pairs:
        return None
    values = np.array(pairs, dtype=float)
    totals = values.sum(axis=0)
    result: dict[str, Any] = {
        "value": float(totals[0] / totals[1]),
        "documents": len(pairs),
    }
    if len(pairs) > 1 and resamples:
        rng = np.random.default_rng(seed)
        indexes = rng.integers(0, len(pairs), size=(resamples, len(pairs)))
        draws = values[indexes].sum(axis=1)
        result["ci95"] = np.quantile(draws[:, 0] / draws[:, 1], [0.025, 0.975]).tolist()
    return result


def summarize(bucket: Bucket, seed: int, resamples: int) -> dict[str, Any]:
    metrics = {}
    for key, values in bucket.metrics.items():
        if key in {"unmatched_regions", "table_parse_failures"} or key.startswith(
            "empty_reference/"
        ):
            metrics[key] = {
                "value": sum(pair[0] for group in values.values() for pair in group),
                "unit": "count",
            }
        else:
            document_average = key.startswith(("ANLS/", "exact_match/")) and key.endswith(
                "/macro"
            )
            estimate = intervals(
                values, seed, resamples, document_average=document_average
            )
            if estimate is not None:
                metrics[key] = estimate
    if bucket.detections:
        from .layout_metrics import layout_intervals

        metrics.update(layout_intervals(bucket.detections, seed, resamples))
    return {
        "counts": dict(bucket.counts),
        "devices": dict(bucket.devices),
        "errors": dict(bucket.errors.most_common(10)),
        "metrics": metrics,
    }


def report_model(
    tasks: list[Task],
    records: dict[str, dict[str, Any]],
    seed: int,
    resamples: int,
) -> tuple[dict[str, Any], dict[str, Bucket]]:
    buckets: dict[str, Bucket] = defaultdict(Bucket)
    for task in tasks:
        value = records[task.key]
        output: dict[str, Contribution] = {}
        boxes: Detections = []
        if value["status"] == "ok":
            try:
                output, boxes = score_task(task, value["prediction"])
            except (ValueError, KeyError, TypeError, Unavailable) as exc:
                value = {**value, "status": "score_error", "error": str(exc)}
        base = f"{task.page.dataset}/{task.page.condition}"
        buckets[base].add(task, value, output, boxes)
        if task.page.condition in {"P1a", "P1b"}:
            buckets["render/P1"].add(task, value, output, boxes)
        for stratum in task.page.strata:
            buckets[f"{base}/{stratum}"].add(task, value, output, boxes)
    cohorts = {
        name: summarize(bucket, seed, resamples if name.count("/") == 1 else 0)
        for name, bucket in buckets.items()
    }
    clean = cohorts.get("render/P0", {}).get("metrics", {})
    deltas = {}
    for condition in ("P1", "P1a", "P1b"):
        degraded = cohorts.get(f"render/{condition}", {}).get("metrics", {})
        deltas[condition] = {
            key: item["value"] - degraded[key]["value"]
            for key, item in clean.items()
            if key in degraded and "unit" not in item
        }
    return {"cohorts": cohorts, "degradation_p0_minus_condition": deltas}, buckets


def paired_comparisons(
    models: dict[str, dict[str, Bucket]],
    seed: int,
    resamples: int,
) -> list[dict[str, Any]]:
    if not resamples:
        return []
    requested = {
        "CER/strict/micro",
        "CER/L2/micro",
        "order_edit/macro",
        "TEDS/strict/macro",
        "TEDS/L2/macro",
        "PersDocBench Markdown/strict/macro",
        "PersDocBench Markdown/L2/macro",
        "ANLS/strict/micro",
        "ANLS/L2/micro",
        "fertility/strict/micro",
        "fertility/L2/micro",
    }
    families: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for left, right in combinations(models, 2):
        for cohort, left_bucket in models[left].items():
            if cohort.count("/") != 1 or cohort not in models[right]:
                continue
            right_bucket = models[right][cohort]
            if any(
                key.endswith(("/error", "/score_error")) and count
                for bucket in (left_bucket, right_bucket)
                for key, count in bucket.counts.items()
            ):
                continue
            for metric in sorted(
                requested & left_bucket.metrics.keys() & right_bucket.metrics.keys()
            ):
                a, b = left_bucket.metrics[metric], right_bucket.metrics[metric]
                if len(a) < 2 or a.keys() != b.keys():
                    continue
                left_docs = np.array(
                    [
                        [sum(component) for component in zip(*a[doc], strict=True)]
                        for doc in sorted(a)
                    ]
                )
                right_docs = np.array(
                    [
                        [sum(component) for component in zip(*b[doc], strict=True)]
                        for doc in sorted(b)
                    ]
                )
                if not np.array_equal(left_docs[:, 1], right_docs[:, 1]):
                    continue
                differences = left_docs[:, 0] - right_docs[:, 0]
                lengths = left_docs[:, 1]
                effect = differences.sum() / lengths.sum()
                draws = np.random.default_rng(seed).integers(
                    0, len(a), size=(resamples, len(a))
                )
                sampled = differences[draws].sum(axis=1) / lengths[draws].sum(axis=1)
                centered = np.abs(sampled - effect)
                p = (np.count_nonzero(centered >= abs(effect)) + 1) / (resamples + 1)
                families[cohort, metric].append(
                    {
                        "dataset_capture": cohort,
                        "metric": metric,
                        "left_model": left,
                        "right_model": right,
                        "effect_left_minus_right": float(effect),
                        "documents": len(a),
                        "ci95": np.quantile(sampled, [0.025, 0.975]).tolist(),
                        "p_bootstrap": float(p),
                    }
                )
    for family in families.values():
        running = 0.0
        for index, item in enumerate(
            sorted(family, key=lambda item: item["p_bootstrap"])
        ):
            running = max(running, min(1, (len(family) - index) * item["p_bootstrap"]))
            item["p_holm"] = running
    return [item for family in families.values() for item in family]


def cell(value: dict[str, Any] | None) -> str:
    if not value:
        return "n/v"
    number = f"{value['value']:.4f}"
    if "ci95" in value:
        low, high = value["ci95"]
        number += f" [{low:.4f}, {high:.4f}]"
    return number


def markdown_summary(report: dict[str, Any]) -> str:
    lines = [
        "# Persian benchmark pilot",
        "",
        "Measured on the workstation (T4). All scores are ratios except tokenizer fertility "
        "(tokens per grapheme), CER (edits per Unicode code point), and WER (edits per word). "
        "Brackets give a document-bootstrap 95% confidence interval.",
        "",
        "Counts show successful and planned requests across tasks. Partial cohorts are labelled. "
        "The JSON report includes every metric, per-stratum results, device counts and errors.",
        "",
        "| Model | Dataset / capture | Requests | Status | CER strict ↓ micro | CER L2 ↓ micro | WER strict ↓ micro | WER L2 ↓ micro | Layout mAP@0.5 ↑ | VQA ANLS strict ↑ | VQA ANLS L2 ↑ |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    values = (
        "CER/strict/micro",
        "CER/L2/micro",
        "WER/strict/micro",
        "WER/L2/micro",
        "mAP@0.5/class_macro",
        "ANLS/strict/micro",
        "ANLS/L2/micro",
    )
    structure_rows = []
    for name, model in report["models"].items():
        for cohort, summary in model["cohorts"].items():
            if cohort.count("/") != 1:
                continue
            counts = summary["counts"]
            ok = sum(count for key, count in counts.items() if key.endswith("/ok"))
            planned = sum(
                count for key, count in counts.items() if key.endswith("/planned")
            )
            status = "complete" if ok == planned else "partial" if ok else "failed"
            scores = " | ".join(cell(summary["metrics"].get(key)) for key in values)
            lines.append(f"| {name} | {cohort} | {ok}/{planned} | {status} | {scores} |")
            if cohort.startswith("render/"):
                structure = " | ".join(
                    cell(summary["metrics"].get(key))
                    for key in (
                        "fertility/strict/micro",
                        "fertility/L2/micro",
                        "round_trip/strict/macro",
                        "round_trip/L2/macro",
                        "order_edit/macro",
                        "TEDS/strict/macro",
                        "TEDS/L2/macro",
                        "PersDocBench Markdown/strict/macro",
                        "PersDocBench Markdown/L2/macro",
                        "KITAB MARS/strict/macro",
                        "KITAB MARS/L2/macro",
                    )
                )
                structure_rows.append(f"| {name} | {cohort} | {structure} |")
    if structure_rows:
        lines.extend(
            [
                "",
                "## Tokenizer and document structure",
                "",
                "| Model | Dataset / capture | Fertility strict ↓ | Fertility L2 ↓ | Round trip strict ↑ | Round trip L2 ↑ | Order edit ↓ | TEDS strict ↑ | TEDS L2 ↑ | Markdown strict ↑ | Markdown L2 ↑ | MARS strict ↑ | MARS L2 ↑ |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
                *structure_rows,
            ]
        )
    lines.extend(["", "P2 capture and ΔP2 are n/v for this pilot."])
    missing_vqa = report["approved_vqa_requests"] == 0
    if missing_vqa:
        lines.extend(
            ["", "No VQA items had a supplied human review and prompt-echo record."]
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs", required=True, type=Path, help="frozen JSON from pilot --check"
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/benchmark/pilot_v1.yaml")
    )
    parser.add_argument("--model", action="append")
    parser.add_argument("--phase", choices=["first", "second", "all"], default="first")
    parser.add_argument(
        "--commands", type=Path, help="JSON mapping model IDs to adapter argv lists"
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--limit", type=int, help="limit source documents per dataset for a smoke test"
    )
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument(
        "--timeout", type=int, default=600, help="command backend timeout, seconds"
    )
    parser.add_argument("--bootstrap-resamples", type=int)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--vqa-approvals", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument(
        "--continue",
        "--resume",
        dest="continue_run",
        action="store_true",
        help=(
            "resume from predictions.sqlite3 in --out after interruption or "
            "power loss: reuse stored results, retry stored errors, and "
            "tolerate runner/device/seed/offline changes"
        ),
    )
    args = parser.parse_args(argv)
    if (
        (args.limit is not None and args.limit < 1)
        or args.max_new_tokens < 1
        or args.timeout < 1
    ):
        parser.error("Limit, maximum new tokens, and timeout must be positive")
    if args.continue_run:
        args.retry_errors = True
    with contextlib.suppress(ValueError, OSError, AttributeError):
        signal.signal(
            signal.SIGTERM,
            lambda *_args: (_ for _ in ()).throw(KeyboardInterrupt),
        )
    try:
        return run(args)
    except KeyboardInterrupt:
        parser.exit(
            130,
            "Interrupted. Stored predictions are kept; rerun with "
            "--continue to resume from the same --out directory.\n",
        )
    except (OSError, ValueError, KeyError, sqlite3.Error, yaml.YAMLError) as exc:
        parser.exit(2, f"Benchmark setup failed: {exc}\n")


def run(args: argparse.Namespace) -> int:
    profile = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    inputs = read_object(args.inputs)
    if inputs["profile_sha256"] != file_sha256(args.config):
        raise ValueError("Preflight and benchmark profiles must match")
    resamples = args.bootstrap_resamples
    if resamples is None:
        resamples = profile["uncertainty"]["bootstrap_resamples"]
    if resamples < 0 or args.seed < 0:
        raise ValueError("Bootstrap resamples and seed must be nonnegative")
    args.commands = read_object(args.commands) if args.commands else {}
    for model, command in args.commands.items():
        if (
            model not in profile["models"]
            or not isinstance(command, list)
            or not command
            or not all(isinstance(token, str) and token for token in command)
        ):
            raise ValueError(f"Invalid backend argv for {model}")
    selected = args.model or [
        key
        for key, item in profile["models"].items()
        if item["phase"] == args.phase or (args.phase == "all" and item["checkpoint"])
    ]
    if not selected or any(
        key not in profile["models"] or not profile["models"][key]["checkpoint"]
        for key in selected
    ):
        raise ValueError("Select an available pilot checkpoint with --model")
    selected = list(dict.fromkeys(selected))
    pages = []
    if render := inputs["datasets"]["render"]:
        pages.extend(render_pages(render, args.limit, args.vqa_approvals))
    if pixel := inputs["datasets"]["persian_pixel"]:
        pages.extend(persian_pixel_pages(pixel, args.limit))
    if not pages:
        raise ValueError("Preflight must contain staged render or Persian Pixel inputs")
    resolved = verify_preflight_inputs(inputs, pages)
    metadata = {
        "inputs_sha256": resolved,
        "profile_sha256": file_sha256(args.config),
        "models": selected,
        "device": args.device,
        "offline": args.offline,
        "limit": args.limit,
        "seed": args.seed,
        "max_new_tokens": args.max_new_tokens,
        "commands": args.commands,
        "timeout": args.timeout,
        "vqa_review_sha256": file_sha256(args.vqa_approvals)
        if args.vqa_approvals
        else None,
        "runner_sha256": file_sha256(Path(__file__)),
    }
    versions = {}
    for package in (
        "torch",
        "transformers",
        "paddleocr",
        "paddlepaddle",
        "paddlepaddle-gpu",
        "parisaocr",
        "surya-ocr",
        "liteparse",
        "ketab-ocr",
    ):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    args.out.mkdir(parents=True, exist_ok=True)
    fingerprint = digest(json.dumps(metadata, sort_keys=True).encode("utf-8"))
    db = open_runs(
        args.out / "predictions.sqlite3", fingerprint, metadata, args.continue_run
    )
    report: dict[str, Any] = {
        "evidence_tier": "T4",
        "run": metadata,
        "references": profile["references"],
        "metric_definitions": profile["metrics"],
        "bootstrap_resamples": resamples,
        "approved_vqa_requests": sum(len(page.questions) for page in pages),
        "models": {},
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": versions,
        },
    }
    compared: dict[str, dict[str, Bucket]] = {}
    try:
        interrupted_name: str | None = None
        for name in selected:
            spec = profile["models"][name]
            print(f"Running {name} ({spec['revision']})", file=sys.stderr, flush=True)
            tasks = tasks_for(pages, spec["tasks"])
            model = RecoveringModel(name, spec.copy(), args)
            interrupted = False
            try:
                records = execute(db, model, tasks, args.retry_errors)
                result, buckets = report_model(tasks, records, args.seed, resamples)
            except KeyboardInterrupt:
                interrupted = True
                interrupted_name = name
                stored = {
                    key: json.loads(result)
                    for key, result in db.execute(
                        "SELECT task, result FROM predictions WHERE model = ?",
                        (name,),
                    )
                }
                records = fill_missing(tasks, stored, model.device)
                result, buckets = report_model(tasks, records, args.seed, resamples)
                print(
                    f"Interrupted during {name}; wrote a partial report from "
                    f"{sum(value['status'] == 'ok' for value in records.values())} "
                    "stored results. Rerun with --continue to resume.",
                    file=sys.stderr,
                    flush=True,
                )
            compared[name] = buckets
            report["models"][name] = {
                **result,
                "checkpoint": spec["checkpoint"],
                "revision": spec["revision"],
                **({"interrupted": True} if interrupted else {}),
                "runtime_events": [
                    event
                    for value in records.values()
                    for event in value.get("events", [])
                ],
                "load_failure": model.failure,
            }
            report["paired_comparisons"] = paired_comparisons(
                compared, args.seed, resamples
            )
            write_report(
                args.out / "metrics.json",
                json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            )
            write_report(args.out / "benchmark.md", markdown_summary(report))
            if interrupted:
                break
    finally:
        db.close()
    if interrupted_name is not None:
        return 130
    failed = any(
        key.endswith(("/error", "/score_error")) and count
        for item in report["models"].values()
        for cohort in item["cohorts"].values()
        for key, count in cohort["counts"].items()
    )
    if failed:
        print(
            "Some cases did not score. Per-model breakdown:",
            file=sys.stderr,
            flush=True,
        )
        for line in failure_summary(report):
            print(line, file=sys.stderr, flush=True)
        print(
            f"Full report: {args.out / 'metrics.json'}\n"
            "Rerun with --retry-errors (or --continue) to retry the failed "
            "cases; successful predictions are reused.",
            file=sys.stderr,
            flush=True,
        )
    return int(failed)


def write_report(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def failure_summary(report: dict[str, Any]) -> list[str]:
    """Group failing cases per model so a nonzero exit explains itself."""
    lines: list[str] = []
    for name, item in report.get("models", {}).items():
        run_errors: Counter[str] = Counter()
        score_errors: Counter[str] = Counter()
        reasons: Counter[str] = Counter()
        for summary in item["cohorts"].values():
            for key, count in summary["counts"].items():
                if key.endswith("/error"):
                    run_errors[key[: -len("/error")]] += count
                elif key.endswith("/score_error"):
                    score_errors[key[: -len("/score_error")]] += count
            reasons.update(summary.get("errors", {}))
        if not run_errors and not score_errors:
            continue
        lines.append(f"{name}:")
        for kind, count in sorted(run_errors.items()):
            lines.append(f"  {kind}: {count} request error(s)")
        for kind, count in sorted(score_errors.items()):
            lines.append(f"  {kind}: {count} scoring error(s)")
        for reason, count in reasons.most_common(5):
            lines.append(f"    {count}x {reason}")
    return lines


if __name__ == "__main__":
    raise SystemExit(main())
