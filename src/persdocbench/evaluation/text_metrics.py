"""Persian normalization and text, tokenizer, and VQA metric contributions."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from decimal import Decimal
from typing import Any

import regex  # type: ignore[import-untyped]
from rapidfuzz.distance import Levenshtein

Contribution = tuple[float, int]
VARIANTS = ("strict", "L2")
DIGITS = "0123456789٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹"
FOLD_DIGITS = str.maketrans(DIGITS[10:], DIGITS[:10] * 2)
FOLD_LETTERS = str.maketrans({"ي": "ی", "ك": "ک", "ۀ": "هٔ", "٬": ",", "٫": "."})
CONTROLS = dict.fromkeys([*range(9), 11, *range(12, 32)])
GRAPHEME = regex.compile(r"\X")
NUMBER = re.compile(r"^([+−-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(.*)$")


def normalize(value: str, variant: str) -> str:
    value = unicodedata.normalize("NFC", value).translate(CONTROLS)
    if variant != "strict":
        value = (
            "".join(
                unicodedata.normalize("NFKC", char)
                if "\ufb50" <= char <= "\ufdff" or "\ufe70" <= char <= "\ufefc"
                else char
                for char in value
            )
            .replace("ـ", "")
            .translate(FOLD_LETTERS)
        )
        if variant == "L2_digits":
            value = value.translate(FOLD_DIGITS)
    return " ".join(value.split())


def add_error_rate(
    metrics: dict[str, Contribution],
    name: str,
    reference: Any,
    prediction: Any,
) -> None:
    if reference:
        edits = Levenshtein.distance(reference, prediction)
        metrics[f"{name}/micro"] = (edits, len(reference))
        metrics[f"{name}/macro"] = (edits / len(reference), 1)


def digit_swaps(reference: str, prediction: str) -> Contribution:
    ref = normalize(reference, "L2")
    pred = normalize(prediction, "L2")
    substitutions = (
        (ref[edit.src_pos], pred[edit.dest_pos])
        for edit in Levenshtein.editops(ref, pred)
        if edit.tag == "replace"
    )
    correct_value = sum(
        left in DIGITS and left.translate(FOLD_DIGITS) == right.translate(FOLD_DIGITS)
        for left, right in substitutions
    )
    return correct_value, sum(char in DIGITS for char in ref)


def ocr_metrics(reference: str, prediction: str) -> dict[str, Contribution]:
    result: dict[str, Contribution] = {}
    for variant in VARIANTS:
        ref, pred = normalize(reference, variant), normalize(prediction, variant)
        result[f"empty_reference/{variant}"] = (float(not ref), 1)
        add_error_rate(result, f"CER/{variant}", ref, pred)
        add_error_rate(
            result, f"CER_gc/{variant}", GRAPHEME.findall(ref), GRAPHEME.findall(pred)
        )
        add_error_rate(result, f"WER/{variant}", ref.split(), pred.split())
    result["digit_swap_rate/L2_digits/micro"] = digit_swaps(reference, prediction)
    return result


def tokenizer_metrics(
    reference: str,
    count: int,
    decoded: str,
    variant: str,
) -> dict[str, Contribution]:
    length = len(GRAPHEME.findall(reference))
    if not length:
        return {}
    return {
        f"fertility/{variant}/micro": (count, length),
        f"fertility/{variant}/macro": (count / length, 1),
        f"round_trip/{variant}/macro": (float(reference == decoded), 1),
    }


def chrf3(reference: str, prediction: str) -> float:
    ref = "".join(reference.split())
    pred = "".join(prediction.split())
    if not ref or not pred:
        return float(ref == pred)
    precision = recall = 0.0
    effective_orders = 0
    for order in range(1, 7):
        gold = Counter(
            ref[index : index + order] for index in range(len(ref) - order + 1)
        )
        guess = Counter(
            pred[index : index + order] for index in range(len(pred) - order + 1)
        )
        if not gold or not guess:
            continue
        overlap = sum((gold & guess).values())
        precision += overlap / sum(guess.values())
        recall += overlap / sum(gold.values())
        effective_orders += 1
    denominator = 9 * precision + recall
    return (
        10 * precision * recall / (effective_orders * denominator) if denominator else 0
    )


def numeric_value(text: str) -> tuple[Decimal, str] | None:
    match = NUMBER.fullmatch(normalize(text, "L2_digits"))
    if match is None:
        return None
    value, unit = match.groups()
    return Decimal(value.replace(",", "").replace("−", "-")), unit


def vqa_metrics(
    question: dict[str, Any],
    prediction: str,
    calendar: str | None = None,
) -> dict[str, Contribution]:
    if not question.get("answerable", True):
        abstained = normalize(prediction, "L2").casefold() in {
            "unanswerable",
            "نامشخص",
            "قابل پاسخ نیست",
            "پاسخ در سند نیست",
        }
        return {"abstention_accuracy/micro": (float(abstained), 1)}
    answer = question["answer"]
    unit = question.get("unit")
    answers = [
        str(answer),
        *(str(value) for value in question.get("acceptable_variants", [])),
    ]
    result: dict[str, Contribution] = {}
    for variant in VARIANTS:
        pred = normalize(prediction, variant)
        references = [normalize(value, variant) for value in answers]
        similarity = max(
            1 - Levenshtein.distance(ref, pred) / max(1, len(ref), len(pred))
            for ref in references
        )
        result[f"exact_match/{variant}/micro"] = (float(pred in references), 1)
        result[f"ANLS/{variant}/micro"] = (similarity if similarity > 0.5 else 0, 1)
    answer_type = question.get("answer_type")
    if answer_type in {"int", "float", "numeric", "number"}:
        expected = numeric_value(str(question.get("normalized_answer", answer)))
        if expected is not None and unit:
            expected = (expected[0], normalize(str(unit), "L2_digits"))
        got = numeric_value(prediction)
        correct = expected is not None and got is not None and expected == got
        result["numeric_accuracy/micro"] = (float(correct), 1)
        if expected is not None and expected[1]:
            unit_match = (
                expected is not None and got is not None and expected[1] == got[1]
            )
            result["unit_match/micro"] = (float(unit_match), 1)
    if answer_type == "mcq":
        result["mcq_accuracy/micro"] = result["exact_match/strict/micro"]
    if question.get("calendar"):
        expected_calendar = str(question["calendar"]).casefold()
        result["calendar_match/micro"] = (
            float(calendar is not None and calendar.casefold() == expected_calendar),
            1,
        )
    return result
