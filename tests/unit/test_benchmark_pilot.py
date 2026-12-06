"""Offline fixtures for the runtime-server preflight."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from persdocbench.evaluation import pilot
from persdocbench.evaluation.pilot_data import (
    check_persian_pixel,
    check_render,
    file_sha256,
)


@pytest.fixture
def render(tmp_path: Path) -> Path:
    root = tmp_path / "render"
    image_rel = "pages/P0/sample_p0.png"
    sidecar_rel = "annotations/P0/sample.json"
    image = root / image_rel
    image.parent.mkdir(parents=True)
    Image.new("RGB", (8, 12), "white").save(image)
    digest = file_sha256(image)
    sidecar = {
        "page_id": "sample_P0",
        "coordinate_system": "pixel_top_left_xy",
        "image_sha256": digest,
        "image_size": [8, 12],
        "annotation_provenance": {"status": "machine_proposed"},
        "blocks": [],
    }
    (root / sidecar_rel).parent.mkdir(parents=True)
    (root / sidecar_rel).write_text(json.dumps(sidecar), encoding="utf-8")
    records = {
        "manifest.json": {
            "units": 1,
            "images": 1,
            "annotation_files": 1,
            "conditions": ["P0"],
            "draft_labels": "draft-labels.jsonl",
        },
        "recipes.jsonl": {
            "unit_id": "sample",
            "condition": "P0",
            "validation": {"ok": True},
            "image": {"file": image.name, "width": 8, "height": 12, "sha256": digest},
            "annotation_file": sidecar_rel,
        },
        "draft-labels.jsonl": {
            "unit_id": "sample",
            "images": {"P0": image_rel},
            "annotations": {"P0": sidecar_rel},
            "review_status": "machine_proposed",
            "questions": [
                {"question_id": "sample:q1", "review_status": "machine_proposed"}
            ],
        },
    }
    for filename, record in records.items():
        (root / filename).write_text(json.dumps(record) + "\n", encoding="utf-8")
    return root


@pytest.mark.parametrize("type_field", ["type", "sample_type"])
def test_persian_pixel_samples_page_rows_and_keeps_exact_row_offsets(
    tmp_path: Path,
    type_field: str,
) -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 12), "white").save(buffer, format="PNG")
    pixel = {"bytes": buffer.getvalue(), "path": "sample.png"}
    rows = [
        {type_field: "line", "sample_id": "line", "text": "رد شود", "image": None},
        {type_field: "page", "sample_id": "a", "text": "صفحه اول", "image": pixel},
        {type_field: "page", "sample_id": "b", "text": "صفحه دوم", "image": pixel},
        {type_field: "page", "sample_id": "a", "text": "صفحه اول", "image": pixel},
    ]
    path = tmp_path / "hf" / "data"
    path.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(rows), path / "page-00000.parquet", row_group_size=2
    )
    (path / "sentence-00000.parquet").write_text("ignored", encoding="utf-8")

    checked = check_persian_pixel(tmp_path, count=2, seed=17)
    assert checked["eligible_page_rows"] == 3
    assert checked == check_persian_pixel(tmp_path, count=2, seed=17)
    assert {row["sample_id"] for row in checked["sample"]} == {"a", "b"}
    for selected in checked["sample"]:
        assert rows[selected["row"]]["sample_id"] == selected["sample_id"]
        assert selected["shard"] == "hf/data/page-00000.parquet"
        assert len(selected["image_sha256"]) == 64
    with pytest.raises(ValueError, match="Only 2 unique page rows"):
        check_persian_pixel(tmp_path, count=3, seed=17)


def test_render_audit_preserves_draft_vqa_status(
    render: Path,
    schema_dir: Path,
) -> None:
    schema = schema_dir / "annotations.schema.json"
    checked = check_render(render, schema, ["P0"])
    assert checked["documents"] == checked["images"] == 1
    assert checked["annotation_review_status"] == {"machine_proposed": 1}
    assert checked["vqa_review_status"] == {"machine_proposed": 1}

    Image.new("RGB", (8, 12), "black").save(render / "pages/P0/sample_p0.png")
    with pytest.raises(ValueError, match="Image digest mismatch"):
        check_render(render, schema, ["P0"])


def test_dry_run_can_build_report_before_data_is_staged(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert pilot.main(["--dry-run", "--model", "bina-koochik", "--model", "baseer"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["datasets"] == {"render": None, "persian_pixel": None}
    assert plan["pixel_target"]["config"] == "page"
    assert plan["pixel_target"]["sample_size"] == 250
    assert plan["vqa_scoring"] == "pending_review_and_prompt_echo_check"
    assert plan["metrics"]["ocr"][0]["variants"] == ["strict", "L2"]
    assert {item["id"]: item["phase"] for item in plan["models"]} == {
        "bina-koochik": "first",
        "baseer": "held",
    }

    assert pilot.main(["--dry-run", "--model", "parisaocr", "--format", "markdown"]) == 0
    report = capsys.readouterr().out
    assert "[givia/ParisaOCR]" in report
    assert "tokens per grapheme" in report
    assert "Qwen" not in report
