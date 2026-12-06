"""Metric contracts and the full workflow using fixtures and an offline adapter."""

from __future__ import annotations

import io
import json
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from persdocbench.adapters import benchmark as adapters
from persdocbench.evaluation import benchmark, pilot
from persdocbench.evaluation.layout_metrics import (
    Region,
    layout_intervals,
    reading_order,
    spatial_nms,
)
from persdocbench.evaluation.table_metrics import (
    markdown_metrics,
    markdown_tables,
    table_metrics,
)
from persdocbench.evaluation.text_metrics import (
    normalize,
    ocr_metrics,
    tokenizer_metrics,
    vqa_metrics,
)


def test_strict_and_l2_keep_persian_distinctions() -> None:
    raw = "  كِتاب\u200cهاي  ۱۲\n"
    assert normalize(raw, "strict") == "كِتاب\u200cهاي ۱۲"
    assert normalize(raw, "L2") == "کِتاب\u200cهای ۱۲"
    result = ocr_metrics("يك ۲", "یک 2")
    assert result["CER/strict/micro"] == (3, 4)
    assert result["CER/L2/micro"] == (1, 4)
    assert result["digit_swap_rate/L2_digits/micro"] == (1, 1)
    assert ocr_metrics("ک", "ککک")["CER/strict/macro"] == (2, 1)
    assert ocr_metrics("ک", "")["CER/strict/macro"] == (1, 1)
    assert "CER/strict/macro" not in ocr_metrics("", "")
    assert tokenizer_metrics("هٔ", 2, "هٔ", "L2")["fertility/L2/micro"] == (2, 1)


def test_layout_uses_confidence_nms_and_reading_sequence() -> None:
    left = Region("paragraph", (0, 0, 20, 20), 0.85)
    right = Region("paragraph", (30, 0, 50, 20), 0.95)
    assert spatial_nms([left, right, left]) == [left, right]
    estimates = layout_intervals(
        {"a": [([right], [right])], "b": [([left], [left])]}, 17, 16
    )
    metric = estimates["mAP@0.5:0.95/class_macro"]
    assert metric["value"] == pytest.approx(1)
    assert metric["ci95"] == pytest.approx([1, 1])
    order = reading_order([right, left], [left, right])
    assert order["order_edit/macro"] == (2, 1)
    assert order["Kendall tau-b/macro"] == (-1, 1)
    assert reading_order([right, left], [left])["unmatched_regions"] == (1, 1)


def test_tables_markdown_and_malformed_prediction() -> None:
    md = "| بخش | مقدار |\n| --- | --- |\n| الف | ۱۲ |"
    tables, text, errors = markdown_tables(md)
    assert len(tables) == 1
    assert not text and errors == 0
    edited, _, _ = markdown_tables(md.replace("۱۲", "12"))
    score = table_metrics(tables, edited, 0)
    assert score["S-TEDS/macro"] == (1, 1)
    assert score["TEDS/strict/macro"][0] < 1
    assert score["table_digit_swap_rate/L2_digits/micro"] == (2, 2)
    assert table_metrics(tables, [], 1)["TEDS/L2/macro"] == (0, 1)
    result = markdown_metrics("# تیتر\n\nداده\n" + md, "**تیتر** داده\n" + md, 0)
    assert result["PersDocBench Markdown/strict/macro"] == (1, 1)


def test_numeric_units_and_unanswerable() -> None:
    question = {"answer_type": "numeric", "answer": 12000, "unit": "ریال"}
    accepted = vqa_metrics(question, "۱۲٬۰۰۰ ریال")
    wrong = vqa_metrics(question, "۱۲٬۰۰۰ تومان")
    assert accepted["numeric_accuracy/micro"] == accepted["unit_match/micro"] == (1, 1)
    assert wrong["numeric_accuracy/micro"] == wrong["unit_match/micro"] == (0, 1)
    assert vqa_metrics({"answerable": False}, "unanswerable") == {
        "abstention_accuracy/micro": (1, 1),
    }


def test_cuda_oom_while_loading_reloads_once_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launches = []

    class MockModel:
        def call(
            self, task: str, image: Image.Image | None, query: str
        ) -> dict[str, str]:
            return {"text": "آزمایش"}

    def load(name: str, spec: dict[str, str], device: str, settings: object) -> MockModel:
        launches.append(device)
        if device == "cuda":
            raise RuntimeError("CUDA out of memory")
        return MockModel()

    monkeypatch.setattr(adapters, "load_backend", load)
    model = adapters.RecoveringModel(
        "qwen3.5-2b",
        {},
        SimpleNamespace(device="cuda", commands={}, offline=True),
    )
    assert model.call("ocr", None) == {"text": "آزمایش"}
    assert model.call("ocr", None) == {"text": "آزمایش"}
    assert launches == ["cuda", "cpu"]


def test_pilot_executes_cpu_fallback_and_resumes_from_sqlite(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = tmp_path / "pixel"
    source.mkdir()
    buffer = io.BytesIO()
    Image.new("RGB", (8, 12), "white").save(buffer, format="PNG")
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "sample_type": "page",
                    "sample_id": "page-one",
                    "text": "سلام",
                    "image": {"bytes": buffer.getvalue()},
                }
            ]
        ),
        source / "page-00000.parquet",
    )
    assert (
        pilot.main(["--check", "--persian-pixel", str(source), "--sample-size", "1"]) == 0
    )
    plan = tmp_path / "preflight.json"
    plan.write_text(capsys.readouterr().out, encoding="utf-8")
    adapter = tmp_path / "adapter.py"
    adapter.write_text(
        """import json
import sys
job = json.load(sys.stdin)
if job["device"] == "cuda":
    sys.exit("CUDA out of memory")
print(json.dumps({"text": "سلام"}))
""",
        encoding="utf-8",
    )
    commands = tmp_path / "commands.json"
    commands.write_text(
        json.dumps({"qwen3.5-2b": [sys.executable, str(adapter)]}), encoding="utf-8"
    )
    output = tmp_path / "result"
    args = [
        "--inputs",
        str(plan),
        "--out",
        str(output),
        "--model",
        "qwen3.5-2b",
        "--commands",
        str(commands),
        "--device",
        "cuda",
        "--offline",
    ]
    assert benchmark.main(args) == 0
    report = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    version = report["models"]["qwen3.5-2b"]
    outcome = version["cohorts"]["persian_pixel/page"]
    assert outcome["metrics"]["CER/strict/micro"]["value"] == 0
    assert outcome["devices"] == {"cpu": 1}
    assert version["runtime_events"][0]["event"] == "cuda_oom_cpu_fallback"
    adapter.write_text("raise RuntimeError('must resume')", encoding="utf-8")
    assert benchmark.main(args) == 0
    connection = sqlite3.connect(output / "predictions.sqlite3")
    try:
        assert connection.execute("SELECT count(*) FROM predictions").fetchone() == (1,)
    finally:
        connection.close()
