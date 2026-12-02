"""Anchor draft Persian VQA to the final, visible document blocks."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from .blocks import strip_inline_figure_markup
from .gates import find_echo

PERSIAN_LETTER = re.compile(r"[آ-غف-ی]")
WORD_EDGE = r"[\w\u200c]"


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
