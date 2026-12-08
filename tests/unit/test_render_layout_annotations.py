from __future__ import annotations

import pytest

from persdocbench.render.layout_annotations import export_layout, read_layout
from persdocbench.render.templates import render_blocks


def test_layout_exports_logical_persian_and_actual_table_cell_geometry() -> None:
    weasyprint = pytest.importorskip("weasyprint")
    blocks = [
        {"type": "paragraph", "text": "نیم‌فاصله و عبارت English حفظ شد."},
        {"type": "table", "header": ["سنجه", "مقدار"], "rows": [["مصرف", "۵٫۸"]]},
    ]
    body, _ = render_blocks(blocks, block_ids=True)
    page = weasyprint.HTML(string=f'<main dir="rtl">{body}</main>').render().pages[0]
    layout = read_layout(page, blocks)
    assert layout["blocks"][0]["text_raw"] == blocks[0]["text"]
    assert layout["blocks"][0]["lines"][0]["direction"] == "mixed"
    document = export_layout(
        layout,
        page_id="sample_P0",
        render_dpi=96,
        base_size=(794, 1123),
        image={"width": 794, "height": 1123, "sha256": "test"},
        effects=[],
    )
    cells = document["tables"][0]["cells"]
    assert [entry["text_raw"] for entry in cells] == ["سنجه", "مقدار", "مصرف", "۵٫۸"]
    assert all(entry["line_ids"] for entry in cells)


def test_projected_capture_annotation_rotates_then_scales_box() -> None:
    native = {
        "blocks": [
            {
                "id": "b0",
                "type": "paragraph",
                "bbox": [60, 40, 80, 50],
                "fragments": [[60, 40, 80, 50]],
                "lines": [],
                "text_raw": "الف",
            }
        ],
        "cells": [],
    }
    effects = [
        {"effect": "rotation", "applied": True, "params": {"degrees": 90}},
        {"effect": "downscale", "applied": True, "params": {"size_after": [50, 50]}},
    ]
    answer = export_layout(
        native,
        page_id="sample_P1b",
        render_dpi=96,
        base_size=(100, 100),
        image={"width": 50, "height": 50, "sha256": "test"},
        effects=effects,
    )
    assert answer["blocks"][0]["bbox"] == [20, 10, 25, 20]
