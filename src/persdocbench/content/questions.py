"""Anchor draft Persian VQA to the final, visible document blocks."""

from __future__ import annotations

import re
from collections.abc import Sequence
from decimal import Decimal, InvalidOperation
from math import isfinite
from typing import Any, cast

from .blocks import strip_inline_figure_markup
from .gates import find_echo, fold_for_matching

PERSIAN_LETTER = re.compile(r"[آ-غف-ی]")
WORD_EDGE = r"[\w\u200c]"
_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩٫٬−", "01234567890123456789.,-")
_WEEKDAY = r"(?:شنبه|یک[‌ ]?شنبه|دو[‌ ]?شنبه|سه[‌ ]?شنبه|چهار[‌ ]?شنبه|پنج[‌ ]?شنبه|جمعه)"
_MEETING = re.compile(rf"(?:نشست|جلسه)[^.!؟\n]{{0,105}}?\bروز\s+({_WEEKDAY})(?![\w‌])")
_FIELDS = {
    "subject": ("موضوع نامه چیست؟", "string"),
    "date": ("تاریخ درج‌شده در این سند چیست؟", "date"),
    "amount_due": ("مبلغ قابل پرداخت چند تومان است؟", "number"),
}
_QUESTION_WORD = re.compile(
    r"(?<!\w)(?:چه|چند(?:م)?|چقدر|کدام|کجا(?:ست)?|چگونه|چطور|چرا|چی(?:ست)?|کی(?:ست)?)(?!\w)"
)
_PREDICATE = re.compile(
    r"(?:چیست|کیست|کجاست|(?:^|[\s‌])(?:است|هست(?:ند)?|نیست(?:ند)?|بود(?:ه|ند)?|نبود|شد(?:ه|ند)?|نشد|"
    r"گردید|کرد(?:ند)?|دارد|ندارد|دارند|داشت(?:ند)?|آمد(?:ه|ند)?|داده|گرفت(?:ه|ند)?|گفت(?:ه|ند)?|"
    r"یافت|یافتند|یابد|رسید(?:ه|ند)?|رسد|داد(?:ند)?|شود|شوند|باشد|باشند|رفت(?:ند)?|"
    r"می[‌ ]?[آ-ی]+|شده[‌ ]?اند|بوده[‌ ]?اند))$"
)
_NUMERIC_TOKEN = re.compile(
    r"(?<![\w\d/.,٬٫])[-+−]?\d+(?:(?:[٬,]\d{3})+)?(?:[.٫]\d+)?(?![\w\d/.,٬٫])"
)
_NEGATION = {
    "است": "نیست",
    "بود": "نبود",
    "شد": "نشد",
    "دارد": "ندارد",
    "داشت": "نداشت",
    "می شود": "نمی شود",
    "می کند": "نمی کند",
    "شده است": "نشده است",
}
_ANSWER_TYPES = {"int": int, "float": float, "boolean": bool, "string": str}


def _text(value: Any) -> str:
    return " ".join(str(value or "").split())


def _exact_token(needle: str, text: str) -> bool:
    if not needle:
        return False
    before = r"(?<!\d[,٬٫.])" if needle[0].isdigit() else ""
    after = r"(?![,٬٫.]\d)" if needle[-1].isdigit() else ""
    return bool(
        re.search(
            rf"(?<!{WORD_EDGE}){before}{re.escape(needle)}{after}(?!{WORD_EDGE})",
            _text(text),
        )
    )


def _number(raw: str) -> int | float | None:
    text = raw.translate(_DIGITS)
    if not re.fullmatch(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d{1,14})(?:\.\d{1,7})?", text):
        return None
    try:
        value = Decimal(text.replace(",", ""))
    except InvalidOperation:
        return None
    return int(value) if value == value.to_integral_value() else float(value)


def make_question(
    question: str,
    answer: str | int | float | bool,
    answer_type: str,
    evidence_ids: list[str],
    *,
    source: str,
    kind: str,
    normalized: int | float | None = None,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "question": question,
        "answer": answer,
        "answer_type": answer_type,
        "answerable": True,
        "evidence_ids": evidence_ids,
        "task": "document_vqa",
        "difficulty": "easy",
        "review_status": "machine_proposed",
        "generation_source": source,
        "fact_kind": kind,
    }
    if normalized is not None:
        item["normalized_answer"] = normalized
    return item


def visible_fragments(block: dict[str, Any]) -> list[str]:
    """Each member is a contiguous source of evidence within the block."""
    kind = block.get("type")
    text = strip_inline_figure_markup(str(block.get("text") or ""))
    if kind == "figure":
        return []
    if kind == "table":
        return [
            str(value)
            for value in (
                block.get("caption"),
                *(block.get("header") or []),
                *(cell for row in (block.get("rows") or []) for cell in row),
            )
            if value
        ]
    if kind == "field":
        return [str(v) for v in (block.get("label"), block.get("value") or text) if v]
    if kind in ("list", "dialogue"):
        return [text, *map(str, block.get("items") or [])]
    return [text] if text else []


def _question_text(raw: Any, kind: str) -> str:
    question = _text(raw)
    stem = question[:-1].rstrip()
    if (
        not question.endswith(("؟", "?"))
        or any(mark in stem for mark in ("؟", "?", "!"))
        or len(question) > 170
        or len(question.split()) > 25
        or find_echo(question)
        or not _PREDICATE.search(stem)
    ):
        return ""
    if kind == "boolean":
        return stem + "؟" if stem.startswith("آیا ") else ""
    return (
        stem + "؟" if not stem.startswith("آیا ") and _QUESTION_WORD.search(stem) else ""
    )


def _boolean_supported(question: str, quote: str, answer: bool) -> bool:
    assertion = fold_for_matching(question.removeprefix("آیا ")[:-1]).strip(" .،؛")
    evidence = fold_for_matching(quote).strip(" .،؛")
    if answer:
        return assertion == evidence
    for positive in sorted(_NEGATION, key=len, reverse=True):
        if assertion.endswith(f" {positive}"):
            opposite = assertion.removesuffix(f" {positive}") + " " + _NEGATION[positive]
            return opposite == evidence
    return False


def _legacy_answer(item: dict[str, Any]) -> dict[str, Any]:
    raw = _text(item.get("answer"))
    numeric = _number(raw)
    display = raw
    if numeric is None and re.search(
        r"(?:چقدر|چند|مقدار|میزان)", _text(item.get("question"))
    ):
        numbers = list(_NUMERIC_TOKEN.finditer(raw))
        if len(numbers) == 1 and numbers[0].start() == 0:
            display = numbers[0][0]
            numeric = _number(display)
    if numeric is None:
        return {**item, "answer": raw, "answer_type": "string", "evidence_quote": raw}
    return {
        **item,
        "answer": numeric,
        "answer_type": "int" if isinstance(numeric, int) else "float",
        "answer_raw": display,
        "evidence_quote": raw,
    }


def validated_model_questions(
    raw: Any,
    blocks: Sequence[dict[str, Any]],
    *,
    model: str,
    legacy: bool = False,
) -> list[dict[str, Any]]:
    """Validate the model's question wording and typed answer against one visible block."""
    if not isinstance(raw, list):
        return []
    indexed = {
        str(block.get("id") or f"b{index}"): block for index, block in enumerate(blocks)
    }
    accepted = []
    for supplied in raw[:8]:
        if not isinstance(supplied, dict):
            continue
        item = _legacy_answer(supplied) if legacy else supplied
        kind = _text(item.get("answer_type")).lower()
        proposed = item.get("answer")
        if _ANSWER_TYPES.get(kind) is not type(proposed):
            continue
        value = cast(str | int | float | bool, proposed)
        if isinstance(value, float) and not isfinite(value):
            continue
        question = _question_text(item.get("question"), kind)
        quote = _text(item.get("evidence_quote"))
        if not question or not quote or find_echo(quote):
            continue
        if kind == "string":
            display = _text(value)
            if (
                not display
                or len(display) > 80
                or len(display.split()) > 6
                or re.search(r"[!?؟؛]|(?<!\d)\.(?!\d)|\.$", display)
                or _PREDICATE.search(display)
            ):
                continue
            value = display
        elif kind == "boolean":
            if not isinstance(value, bool) or not _boolean_supported(
                question, quote, value
            ):
                continue
            display = "بله" if value else "خیر"
        else:
            display = _text(item.get("answer_raw"))
            if not display or not _exact_token(display, quote):
                spellings = {
                    match[0]
                    for match in _NUMERIC_TOKEN.finditer(quote)
                    if _number(match[0]) == value
                }
                display = next(iter(spellings), "") if len(spellings) == 1 else ""
            if _number(display) != value:
                continue
        if kind != "boolean" and (
            not _exact_token(display, quote) or _exact_token(display, question)
        ):
            continue
        role = _text(item.get("evidence_role"))
        block_id = _text(item.get("block_id"))
        evidence_ids = item.get("evidence_ids") or ([block_id] if block_id else [])
        if not isinstance(evidence_ids, list) or len(evidence_ids) > 1:
            continue
        if not evidence_ids and not role:
            continue
        matches = [
            key
            for key, block in indexed.items()
            if (not evidence_ids or key in evidence_ids)
            and (not role or role in (block.get("role"), block.get("type")))
            and any(
                _exact_token(quote, fragment) for fragment in visible_fragments(block)
            )
        ]
        if len(matches) != 1:
            continue
        accepted.append(
            {
                **make_question(
                    question, value, kind, matches, source="llm", kind="direct_lookup"
                ),
                "answer_raw": display,
                "evidence_quote": quote,
                "question_model": model,
            }
        )
    return accepted


def model_questions_for(
    record: dict[str, Any], blocks: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    refresh = record.get("vqa_refresh") or {}
    if "llm_questions" in record:
        return validated_model_questions(
            record["llm_questions"],
            blocks,
            model=str(refresh.get("model") or record.get("model") or "n/v"),
        )
    if record.get("provider_output") and record.get("model"):
        return validated_model_questions(
            record.get("questions"), blocks, model=str(record["model"]), legacy=True
        )
    return []


def combine_questions(
    unit_id: str, *groups: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    combined: dict[str, dict[str, Any]] = {}
    for group in groups:
        for item in group:
            key = fold_for_matching(item["question"]).rstrip("؟?")
            combined.setdefault(key, item)
    return [
        {**item, "question_id": f"{unit_id}:q{index}"}
        for index, item in enumerate(combined.values(), start=1)
    ]


def typed_questions(
    unit_id: str,
    facts: Any,
    blocks: Sequence[dict[str, Any]],
    *,
    include_title: bool = False,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for index, block in enumerate(blocks):
        role = str(block.get("role") or "")
        block_id = str(block.get("id") or f"b{index}")
        if (
            include_title
            and block.get("type") == "title"
            and (title := _text(block.get("text")))
            and not find_echo(title)
            and not any(item["fact_kind"] == "title" for item in items)
        ):
            items.append(
                make_question(
                    "عنوان کامل این صفحه چیست؟",
                    title,
                    "string",
                    [block_id],
                    source="visible_block",
                    kind="title",
                )
            )
        if (
            role in _FIELDS
            and block.get("type") == "field"
            and (answer := _text(block.get("value")))
        ):
            question, answer_type = _FIELDS[role]
            numeric = _number(answer) if answer_type == "number" else None
            if not find_echo(answer) and (answer_type != "number" or numeric is not None):
                items.append(
                    make_question(
                        question,
                        answer,
                        answer_type,
                        [block_id],
                        source="visible_block",
                        kind=role,
                        normalized=numeric,
                    )
                )
        if block.get("type") == "paragraph" and (
            meeting := _MEETING.search(_text(block.get("text")))
        ):
            items.append(
                make_question(
                    "روز برگزاری نشست یادشده چه روزی است؟",
                    meeting[1],
                    "string",
                    [block_id],
                    source="visible_block",
                    kind="weekday",
                )
            )

    for fact in facts[:5] if isinstance(facts, list) else []:
        if not isinstance(fact, dict):
            continue
        kind = fact.get("kind")
        role, label, answer = (
            _text(fact.get(key)) for key in ("evidence_role", "label", "answer")
        )
        if not role or not answer or len(answer) > 90 or find_echo(answer):
            continue
        if (
            not PERSIAN_LETTER.search(label)
            or len(label.split()) > 7
            or re.search(r"[.!؟?<>\n]", label)
            or find_echo(label)
        ):
            continue
        if kind == "quantity":
            number = _number(answer)
            if number is None:
                continue
            question, answer_type = (
                f"مقدار {label.removeprefix('مقدار ')} چقدر است؟",
                "number",
            )
        elif kind == "weekday" and re.fullmatch(_WEEKDAY, answer):
            question, answer_type, number = f"{label} در چه روزی بود؟", "string", None
        elif kind == "place":
            question, answer_type, number = f"محل {label} کجا بود؟", "entity", None
        else:
            continue
        evidence = []
        for index, block in enumerate(blocks):
            if role not in {block.get("role"), block.get("type")}:
                continue
            fragments = visible_fragments(block)
            matches = [
                fragment for fragment in fragments if _exact_token(answer, fragment)
            ]
            if matches and any(label in _text(fragment) for fragment in fragments):
                evidence.append(str(block.get("id") or f"b{index}"))
        if len(evidence) == 1:
            items.append(
                make_question(
                    question,
                    answer,
                    answer_type,
                    evidence,
                    source="grounded_fact",
                    kind=str(kind),
                    normalized=number,
                )
            )

    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        grouped.setdefault(item["question"], []).append(item)
    return [
        {**choices[0], "question_id": f"{unit_id}:q{index}"}
        for index, choices in enumerate(
            (
                values
                for values in grouped.values()
                if len({item["answer"] for item in values}) == 1
            ),
            start=1,
        )
    ][:5]


def draft_questions(
    unit_id: str,
    raw: Any,
    blocks: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], set[str]]:
    if not isinstance(raw, list):
        return [], set()
    questions: list[dict[str, Any]] = []
    seen: set[str] = set()
    evidence_roles: set[str] = set()
    for item in raw[:6]:
        if not isinstance(item, dict):
            continue
        question = " ".join(str(item.get("question") or "").split())
        if (
            not PERSIAN_LETTER.search(question)
            or not question.endswith(("؟", "?"))
            or len(question) > 220
            or question in seen
            or find_echo(question)
        ):
            continue
        answer_role = item.get("answer_role")
        role = str(item.get("evidence_role") or "")
        answer = " ".join(str(item.get("answer") or "").split())
        if answer_role == "amount_due" or role == "amount_due":
            role = "amount_due"
            answer = next(
                (
                    str(block.get("value") or "")
                    for block in blocks
                    if block.get("role") == role and block.get("type") == "field"
                ),
                "",
            )
        if not answer or len(answer) > 160 or find_echo(answer):
            continue
        # A thousands or decimal separator is part of the neighbouring number.
        before = r"(?<!\d[,٬٫.])" if answer[0].isdigit() else ""
        after = r"(?![,٬٫.]\d)" if answer[-1].isdigit() else ""
        pattern = re.compile(
            rf"(?<!{WORD_EDGE}){before}{re.escape(answer)}{after}(?!{WORD_EDGE})"
        )
        evidence = next(
            (
                (index, str(block.get("role") or block.get("type")))
                for index, block in enumerate(blocks)
                if (not role or role in (block.get("role"), block.get("type")))
                and (
                    answer == " ".join(str(block.get("value") or "").split())
                    if role in {"subject", "date", "amount_due"}
                    else any(
                        pattern.search(" ".join(text.split()))
                        for text in visible_fragments(block)
                    )
                )
            ),
            None,
        )
        if evidence is None:
            continue
        index, matched_role = evidence
        evidence_roles.add(matched_role)
        seen.add(question)
        questions.append(
            {
                "question_id": f"{unit_id}:q{len(questions) + 1}",
                "question": question,
                "answer": answer,
                "answer_type": "text",
                "answerable": True,
                "evidence_ids": [f"b{index}"],
                "task": "document_vqa",
                "difficulty": "easy",
                "review_status": "machine_proposed",
            }
        )
        if len(questions) == 3:
            break
    return questions, evidence_roles
