from __future__ import annotations

import pytest

from persdocbench.content.invoices import (
    ROLL_RECEIPT,
    SALES_INVOICE,
    assemble_invoice,
    invoice_checks,
    price_plan,
)


@pytest.mark.parametrize("variant", [SALES_INVOICE, ROLL_RECEIPT])
def test_provider_item_descriptions_gain_exact_line_amounts_and_totals(
    variant: str,
) -> None:
    unit_id = "financial_invoice_0001"
    descriptions = [
        [f"RAM-{i}", "حافظه DDR5"] if variant == SALES_INVOICE else ["برنج پنج کیلویی"]
        for i in range(len(price_plan(unit_id, variant)))
    ]
    payload = {
        "blocks": [
            {"type": "subtitle", "text": "نمونهٔ آموزشی"},
            {"type": "table", "role": "line_items", "rows": descriptions},
            *(
                {"type": "field", "role": role, "value": "نمونه"}
                for role in (
                    "seller",
                    "buyer",
                    "invoice_details",
                    "payment",
                    "terms",
                    "signatures",
                )
            ),
        ]
    }
    composed, error = assemble_invoice(
        payload, unit_id=unit_id, variant=variant, digit_style="fa_digits"
    )
    assert not error
    assert invoice_checks(composed["blocks"], variant) == []
    assert payload["blocks"][1]["rows"] == descriptions
    composed["blocks"][1]["rows"][0][-1] = "۰"
    assert invoice_checks(composed["blocks"], variant) == ["invoice_item_arithmetic"]
