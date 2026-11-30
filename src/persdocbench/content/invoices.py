"""Paperwork-specific checks for model-generated sales invoices and receipts."""

from __future__ import annotations

import random
import re
from collections.abc import Mapping, Sequence
from typing import Any

SALES_INVOICE = "sales_invoice"
ROLL_RECEIPT = "roll_receipt"
TOTAL_ROLES = ("subtotal", "discount_total", "tax_total", "amount_due")
_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩٬", "01234567890123456789,")
_INTEGER = re.compile(r"(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)")


def price_plan(unit_id: str, variant: str) -> list[tuple[int, int, int]]:
    """Seed the quantities, unit prices and per-line discounts in tomans."""
    rng = random.Random(f"{variant}|{unit_id}")
    factor = 10_000 if variant == SALES_INVOICE else 1_000
    return [
        (
            rng.choice([1, 1, 2, 3]),
            rng.randrange(25, 360) * factor,
            rng.randrange(4) * factor,
        )
        for _ in range(rng.randrange(6, 10))
    ]


def assemble_invoice(
    payload: dict[str, Any],
    *,
    unit_id: str,
    variant: str,
    digit_style: str,
) -> tuple[dict[str, Any], str]:
    """Combine provider-written descriptions and metadata with the price schedule."""
    blocks = payload["blocks"]
    table: dict[str, Any] = next(
        (b for b in blocks if b.get("type") == "table" and b.get("role") == "line_items"),
        {},
    )
    lines = price_plan(unit_id, variant)
    rows = table.get("rows") or []
    sales = variant == SALES_INVOICE
    expected_columns = 2 if sales else 1
    if len(rows) != len(lines) or any(len(row) != expected_columns for row in rows):
        return payload, "invoice_description_table_shape"

    def amount(value: int) -> str:
        result = f"{value:,}"
        if digit_style != "latin_digits":
            result = result.translate(str.maketrans("0123456789,", "۰۱۲۳۴۵۶۷۸۹٬"))
        return result

    gross = sum(qty * price for qty, price, _ in lines)
    discounts = sum(discount for _, _, discount in lines)
    tax = (gross - discounts) // 10 if sales else 0
    item_header = ["ردیف", "کد کالا", "شرح قطعه"] if sales else ["نام کالا"]
    item_table = {
        **table,
        "header": [*item_header, "تعداد", "قیمت واحد", "تخفیف", "مبلغ نهایی"],
        "rows": [
            ([amount(index)] if sales else [])
            + row
            + [
                amount(qty),
                amount(price),
                amount(discount),
                amount(qty * price - discount),
            ]
            for index, (row, (qty, price, discount)) in enumerate(
                zip(rows, lines, strict=True), 1
            )
        ],
    }
    totals = [
        {"type": "field", "role": role, "label": label, "value": amount(value)}
        for role, label, value in zip(
            TOTAL_ROLES,
            [
                "جمع اولیه (تومان)",
                "تخفیف کل (تومان)",
                "مالیات فرضی (تومان)",
                "مبلغ قابل پرداخت (تومان)",
            ],
            [gross, discounts, tax, gross - discounts + tax],
            strict=True,
        )
    ]
    combined = []
    for block in blocks:
        if block is table:
            combined.extend([item_table, *totals])
        else:
            combined.append(block)
    return {**payload, "blocks": combined, "invoice_price_source": "seeded_schedule"}, ""


def _integer(value: str) -> int:
    digits = value.strip().translate(_DIGITS)
    if not _INTEGER.fullmatch(digits) or len(digits) > 18:
        raise ValueError(value)
    return int(digits.replace(",", ""))


def invoice_checks(blocks: Sequence[Mapping[str, Any]], variant: str) -> list[str]:
    """Check the document structure and recompute its displayed amounts in tomans."""
    by_role: dict[str, list[Mapping[str, Any]]] = {}
    for block in blocks:
        role = str(block.get("role") or "")
        by_role.setdefault(role, []).append(block)

    sales = variant == SALES_INVOICE
    expected = {"seller", "invoice_details", "payment", "terms", *TOTAL_ROLES}
    if sales:
        expected.update({"buyer", "signatures"})
    if expected - by_role.keys():
        return ["invoice_missing_sections"]
    if not any(
        b.get("type") == "subtitle" and "آموزشی" in str(b.get("text")) for b in blocks
    ):
        return ["invoice_missing_sample_notice"]

    tables = by_role.get("line_items") or []
    if len(tables) != 1 or tables[0].get("type") != "table":
        return ["invoice_missing_item_table"]
    table = tables[0]
    columns = 7 if sales else 5
    header = table.get("header") or []
    rows = table.get("rows") or []
    if len(header) != columns or not all(header) or not 6 <= len(rows) <= 10:
        return ["invoice_item_table_shape"]
    if any(len(row) != columns or not all(row) for row in rows):
        return ["invoice_item_table_shape"]
    name_column = 2 if sales else 0
    if any(
        re.match(r"^(?:محصول|کالا|قطعه|قلم)\s+[^\s]{1,3}(?:\s*\(|$)", row[name_column])
        for row in rows
    ):
        return ["invoice_placeholder_item"]
    if any(
        len(by_role[r]) != 1 or by_role[r][0].get("type") != "field" for r in TOTAL_ROLES
    ):
        return ["invoice_totals_shape"]

    gross = 0
    discounts = 0
    try:
        for row in rows:
            quantity, price, discount, net = (_integer(v) for v in row[-4:])
            line_gross = quantity * price
            if quantity < 1 or discount > line_gross or net != line_gross - discount:
                return ["invoice_item_arithmetic"]
            gross += line_gross
            discounts += discount
        subtotal, discount_total, tax, total = (
            _integer(str(by_role[role][0].get("value") or "")) for role in TOTAL_ROLES
        )
    except ValueError:
        return ["invoice_invalid_amount"]
    if (subtotal, discount_total, total) != (gross, discounts, gross - discounts + tax):
        return ["invoice_total_arithmetic"]
    return []
