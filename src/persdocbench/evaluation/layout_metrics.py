"""Bounding-box AP and reading order over the benchmark region ontology."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
from rapidfuzz.distance import Levenshtein

from .text_metrics import Contribution

EXCLUDE_ORDER = {"header", "footer", "page_number", "watermark", "barcode_qr"}
THRESHOLDS = [value / 100 for value in range(50, 96, 5)]


@dataclass(frozen=True)
class Region:
    label: str
    box: tuple[float, float, float, float]
    score: float | None = None


def regions(data: list[dict[str, Any]], size: tuple[int, int]) -> list[Region]:
    width, height = size
    output = []
    for region in sorted(data, key=lambda value: value.get("reading_order", 0)):
        x0, y0, x1, y1 = map(float, region["bbox"])
        if not all(map(math.isfinite, (x0, y0, x1, y1))):
            raise ValueError("Region coordinates must be finite")
        label = region["type"]
        score = region.get("score")
        if score is not None and (not math.isfinite(score) or not 0 <= score <= 1):
            raise ValueError("Detection score must be a fraction between 0 and 1")
        box = (max(0, x0), max(0, y0), min(width, x1), min(height, y1))
        if box[0] < box[2] and box[1] < box[3]:
            output.append(Region(label, box, score))
    return output


def iou(left: Region, right: Region) -> float:
    l0, l1, l2, l3 = left.box
    r0, r1, r2, r3 = right.box
    intersection = max(0, min(l2, r2) - max(l0, r0)) * max(0, min(l3, r3) - max(l1, r1))
    return intersection / ((l2 - l0) * (l3 - l1) + (r2 - r0) * (r3 - r1) - intersection)


def spatial_nms(predictions: list[Region]) -> list[Region]:
    keep: list[int] = []
    for index in sorted(
        range(len(predictions)), key=lambda index: -(predictions[index].score or 0)
    ):
        region = predictions[index]
        if all(
            region.label != predictions[other].label
            or iou(region, predictions[other]) < 0.9
            for other in keep
        ):
            keep.append(index)
    return [predictions[index] for index in sorted(keep)]


def reading_order(
    reference: list[Region], prediction: list[Region]
) -> dict[str, Contribution]:
    ref = [value for value in reference if value.label not in EXCLUDE_ORDER]
    pred = [value for value in prediction if value.label not in EXCLUDE_ORDER]
    candidates = sorted(
        (-iou(left, right), i, j)
        for i, left in enumerate(ref)
        for j, right in enumerate(pred)
        if left.label == right.label
    )
    matches: dict[int, int] = {}
    matched_refs: set[int] = set()
    for overlap, i, j in candidates:
        if overlap > -0.5:
            break
        if j not in matches and i not in matched_refs:
            matches[j] = i
            matched_refs.add(i)
    paired = [matches[j] for j in sorted(matches)]
    order = [*paired, *(len(ref) + j for j in range(len(pred)) if j not in matches)]
    concordant = sum(i < j for i, j in combinations(paired, 2))
    matched_pairs = math.comb(len(paired), 2)
    reference_pairs = math.comb(len(ref), 2)
    result: dict[str, Contribution] = {
        "order_edit/macro": (
            Levenshtein.distance(list(range(len(ref))), order) / max(1, len(ref) - 1),
            1,
        ),
        "unmatched_regions": (len(ref) + len(pred) - 2 * len(matches), 1),
    }
    if matched_pairs:
        result["Kendall tau-b/macro"] = (
            (2 * concordant - matched_pairs) / matched_pairs,
            1,
        )
    if reference_pairs:
        result["block_pair_accuracy/macro"] = (concordant / reference_pairs, 1)
    return result


Detections = list[tuple[list[Region], list[Region]]]


def detection_matches(
    reference: list[Region],
    prediction: list[Region],
    threshold: float,
) -> list[tuple[float, bool]]:
    remaining = set(range(len(reference)))
    matches: list[tuple[float, bool]] = []
    for region in sorted(prediction, key=lambda region: -(region.score or 0))[:100]:
        overlap, index = max(
            ((iou(region, reference[i]), i) for i in remaining), default=(0, -1)
        )
        hit = overlap >= threshold
        if hit:
            remaining.remove(index)
        matches.append((region.score or 0, hit))
    return matches


def class_ap(detections: Detections, threshold: float) -> tuple[float, float, float]:
    total = sum(len(reference) for reference, _ in detections)
    matches = [
        pair
        for reference, prediction in detections
        for pair in detection_matches(reference, prediction, threshold)
    ]
    matches.sort(key=lambda entry: -entry[0])
    curve = []
    tp = 0
    for count, (_, matched) in enumerate(matches, 1):
        tp += matched
        curve.append((tp / total if total else 0.0, tp / count))
    ap = 0.0
    index = len(curve) - 1
    best = 0.0
    for point in range(100, -1, -1):
        while index >= 0 and curve[index][0] >= point / 100:
            best = max(best, curve[index][1])
            index -= 1
        ap += best / 101
    return ap, tp / len(matches) if matches else 0, tp / total if total else 0


def layout_scores(pages: Detections) -> dict[str, float]:
    by_class: dict[str, Detections] = defaultdict(list)
    for refs, preds in pages:
        for label in sorted({region.label for region in [*refs, *preds]}):
            by_class[label].append(
                (
                    [region for region in refs if region.label == label],
                    [region for region in preds if region.label == label],
                )
            )
    ap50: list[float] = []
    ap: list[float] = []
    output = {}
    for label, population in by_class.items():
        first, precision, recall = class_ap(population, 0.5)
        output[f"precision@0.5/{label}"] = precision
        output[f"recall@0.5/{label}"] = recall
        output[f"F1@0.5/{label}"] = (
            2 * precision * recall / (precision + recall) if precision + recall else 0
        )
        if any(refs for refs, _ in population):
            ap50.append(first)
            ap.extend(class_ap(population, threshold)[0] for threshold in THRESHOLDS)
    if ap50:
        output["mAP@0.5/class_macro"] = sum(ap50) / len(ap50)
        output["mAP@0.5:0.95/class_macro"] = sum(ap) / len(ap)
    return output


def layout_intervals(
    documents: dict[str, Detections],
    seed: int,
    resamples: int,
) -> dict[str, Any]:
    cases = [documents[key] for key in sorted(documents)]
    point = layout_scores([page for pages in cases for page in pages])
    result: dict[str, Any] = {
        key: {"value": value, "documents": len(cases)} for key, value in point.items()
    }
    if len(cases) < 2 or not resamples or "mAP@0.5/class_macro" not in point:
        return result

    by_class: dict[str, list[tuple[int, list[Region], list[Region]]]] = defaultdict(list)
    for index, pages in enumerate(cases):
        for refs, preds in pages:
            for label in {region.label for region in [*refs, *preds]}:
                by_class[label].append(
                    (
                        index,
                        [region for region in refs if region.label == label],
                        [region for region in preds if region.label == label],
                    )
                )
    counts = np.random.default_rng(seed).multinomial(
        len(cases), np.full(len(cases), 1 / len(cases)), size=resamples
    )
    ap50, ap, class_count = np.zeros((3, resamples))
    recalls = np.arange(101) / 100
    for label in sorted(by_class):
        population = by_class[label]
        truth = np.zeros(len(cases), dtype=int)
        for index, refs, _ in population:
            truth[index] += len(refs)
        if not truth.any():
            continue
        totals = counts @ truth
        class_count += totals > 0
        for threshold in THRESHOLDS:
            ranked = [
                (score, index, hit)
                for index, refs, preds in population
                for score, hit in detection_matches(refs, preds, threshold)
            ]
            if not ranked:
                continue
            ranked.sort(key=lambda entry: -entry[0])
            indexes = [index for _, index, _ in ranked]
            hits = np.asarray([hit for _, _, hit in ranked])
            values = np.zeros(resamples)
            # Bound temporary arrays independently of the number of bootstrap draws.
            for start in range(0, resamples, 32):
                stop = min(start + 32, resamples)
                weight = counts[start:stop, indexes]
                tp = np.cumsum(weight * hits, axis=1)
                predicted = np.cumsum(weight, axis=1)
                precision = tp / np.maximum(1, predicted)
                envelope = np.maximum.accumulate(precision[:, ::-1], axis=1)[:, ::-1]
                for row, total in enumerate(totals[start:stop]):
                    if total:
                        positions = np.searchsorted(tp[row], recalls * total, side="left")
                        eligible = positions < len(ranked)
                        values[start + row] = (
                            envelope[row, positions[eligible]].sum() / 101
                        )
            ap += values / len(THRESHOLDS)
            if threshold == 0.5:
                ap50 += values
    present = class_count > 0
    if present.any():
        for key, values in (
            ("mAP@0.5/class_macro", ap50),
            ("mAP@0.5:0.95/class_macro", ap),
        ):
            result[key]["ci95"] = np.quantile(
                values[present] / class_count[present], [0.025, 0.975]
            ).tolist()
    return result
