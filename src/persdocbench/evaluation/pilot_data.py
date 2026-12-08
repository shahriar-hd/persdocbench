"""Validate a render export and sample staged Persian Pixel page shards."""

from __future__ import annotations

import hashlib
import io
import json
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jsonschema import (  # type: ignore[import-untyped]
    Draft202012Validator,
    ValidationError,
)
from PIL import Image


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def jsonl_rows(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                value = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"Invalid JSON in {path}, line {number}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Expected a JSON object in {path}, line {number}")
            yield value


def inside(root: Path, member: str) -> Path:
    relative = Path(member)
    path = (root / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(root):
        raise ValueError(f"Artifact path escapes {root}: {member}")
    return path


def check_render(root: Path, schema: Path, conditions: Sequence[str]) -> dict[str, Any]:
    root = root.resolve()
    manifest_path = root / "manifest.json"
    recipes_path = root / "recipes.jsonl"
    manifest = read_object(manifest_path)
    if set(manifest["conditions"]) != set(conditions):
        raise ValueError("Render capture conditions differ from the pilot configuration")
    validator = Draft202012Validator(read_object(schema))
    images: dict[str, dict[str, str]] = defaultdict(dict)
    annotations: dict[str, dict[str, str]] = defaultdict(dict)
    annotation_status: Counter[str] = Counter()
    images_with_tables: Counter[str] = Counter()
    sidecar_digests: dict[str, str] = {}
    image_paths: set[Path] = set()
    annotation_paths: set[Path] = set()
    for recipe in jsonl_rows(recipes_path):
        unit, condition = recipe["unit_id"], recipe["condition"]
        if condition not in conditions or condition in images[unit]:
            raise ValueError(f"Unexpected or duplicate render entry: {unit}/{condition}")
        if recipe["validation"].get("ok") is not True:
            raise ValueError(f"Render validation failed: {unit}/{condition}")
        image = recipe["image"]
        filename = image["file"]
        if Path(filename).name != filename:
            raise ValueError(f"Expected an image filename for {unit}/{condition}")
        image_rel = f"pages/{condition}/{filename}"
        image_path = inside(root, image_rel)
        annotation_rel = recipe["annotation_file"]
        annotation_path = inside(root, annotation_rel)
        if image_path in image_paths or annotation_path in annotation_paths:
            raise ValueError(
                f"Image or annotation is linked multiple times for {unit}/{condition}"
            )
        image_paths.add(image_path)
        annotation_paths.add(annotation_path)
        annotation = read_object(annotation_path)
        try:
            validator.validate(annotation)
        except ValidationError as exc:
            raise ValueError(
                f"Invalid annotation {exc.json_path} in {annotation_rel}"
            ) from exc
        sha256 = file_sha256(image_path)
        if image["sha256"] != sha256 or annotation["image_sha256"] != sha256:
            raise ValueError(f"Image digest mismatch for {unit}/{condition}")
        expected_size = (image["width"], image["height"])
        with Image.open(image_path) as png:
            if png.format != "PNG" or png.size != expected_size:
                raise ValueError(f"Unexpected image format or dimensions in {image_rel}")
            png.verify()
        if annotation["page_id"] != f"{unit}_{condition}" or annotation[
            "image_size"
        ] != list(expected_size):
            raise ValueError(f"Annotation linkage mismatch for {unit}/{condition}")
        sidecar_digests[annotation_rel] = file_sha256(annotation_path)
        status = annotation.get("annotation_provenance", {}).get("status", "n/v")
        annotation_status[status] += 1
        if annotation.get("tables"):
            images_with_tables[condition] += 1
        images[unit][condition] = image_rel
        annotations[unit][condition] = annotation_rel

    image_count = sum(map(len, images.values()))
    if not images or any(
        set(captures) != set(conditions) for captures in images.values()
    ):
        raise ValueError("Each document must have every configured capture")
    manifest_counts = (
        manifest["units"],
        manifest["images"],
        manifest["annotation_files"],
    )
    if (len(images), image_count, len(sidecar_digests)) != manifest_counts:
        raise ValueError("Recipe counts do not match the render manifest")

    label_status: Counter[str] = Counter()
    question_status: Counter[str] = Counter()
    labels_name = manifest.get("draft_labels")
    labels_digest = None
    if labels_name:
        labels_path = inside(root, labels_name)
        labels_digest = file_sha256(labels_path)
        seen: set[str] = set()
        for label in jsonl_rows(labels_path):
            unit = label["unit_id"]
            if unit in seen or unit not in images:
                raise ValueError(f"Unexpected or duplicate label document: {unit}")
            seen.add(unit)
            if (
                label["images"] != images[unit]
                or label["annotations"] != annotations[unit]
            ):
                raise ValueError(f"Draft label linkage mismatch: {unit}")
            label_status[label.get("review_status", "n/v")] += 1
            ids: set[str] = set()
            for question in label["questions"]:
                question_id = question["question_id"]
                if question_id in ids:
                    raise ValueError(f"Duplicate VQA item in {unit}: {question_id}")
                ids.add(question_id)
                question_status[question.get("review_status", "n/v")] += 1
        if seen != images.keys():
            raise ValueError("Draft labels do not cover all rendered documents")
        expected_questions = manifest.get("draft_vqa_questions")
        if (
            expected_questions is not None
            and sum(question_status.values()) != expected_questions
        ):
            raise ValueError("Draft VQA item count does not match the render manifest")

    sidecar_bytes = json.dumps(sidecar_digests, sort_keys=True).encode("utf-8")
    return {
        "root": str(root),
        "documents": len(images),
        "images": image_count,
        "images_by_capture": dict.fromkeys(conditions, len(images)),
        "images_with_tables_by_capture": dict(images_with_tables),
        "annotation_review_status": dict(annotation_status),
        "document_label_review_status": dict(label_status),
        "vqa_review_status": dict(question_status),
        "manifest_sha256": file_sha256(manifest_path),
        "recipes_sha256": file_sha256(recipes_path),
        "draft_labels_sha256": labels_digest,
        "sidecar_index_sha256": hashlib.sha256(sidecar_bytes).hexdigest(),
    }


@dataclass(frozen=True)
class PixelRow:
    shard: Path
    row: int
    sample_id: str
    reference_sha256: str

    def rank(self, seed: int) -> bytes:
        key = json.dumps([seed, self.sample_id, self.shard.name, self.row])
        return hashlib.sha256(key.encode("utf-8")).digest()


def pixel_candidates(shard: Path) -> Iterator[PixelRow]:
    import pyarrow.parquet as pq  # type: ignore[import-untyped]

    with closing(pq.ParquetFile(shard)) as parquet:
        names = set(parquet.schema_arrow.names)
        type_columns = [name for name in ("type", "sample_type") if name in names]
        if not type_columns or not {"text", "image"}.issubset(names):
            raise ValueError(
                f"Expected page type, text and image columns in {shard.name}"
            )
        id_column = next((name for name in ("sample_id", "id") if name in names), None)
        columns = [*type_columns, "text"]
        if id_column:
            columns.append(id_column)
        batches = parquet.iter_batches(batch_size=256, columns=columns)
        for number, row in enumerate(
            row for batch in batches for row in batch.to_pylist()
        ):
            if any(row[column] != "page" for column in type_columns):
                continue
            reference = row["text"]
            if not isinstance(reference, str) or not reference.strip():
                raise ValueError(f"Missing page reference in {shard.name} row {number}")
            source_id = row.get(id_column) if id_column else None
            sample_id = (
                str(source_id)
                if source_id not in (None, "")
                else f"{shard.stem}:{number}"
            )
            yield PixelRow(
                shard,
                number,
                sample_id,
                hashlib.sha256(reference.encode("utf-8")).hexdigest(),
            )


def pixel_image_digests(shard: Path, selected: dict[int, PixelRow]) -> dict[str, str]:
    import pyarrow.parquet as pq

    digests: dict[str, str] = {}
    with closing(pq.ParquetFile(shard)) as parquet:
        offset = 0
        for group in range(parquet.num_row_groups):
            stop = offset + parquet.metadata.row_group(group).num_rows
            indexes = [index for index in selected if offset <= index < stop]
            if indexes:
                images = parquet.read_row_group(group, columns=["image"]).column("image")
                for index in indexes:
                    cell = images[index - offset].as_py()
                    data = cell.get("bytes") if isinstance(cell, dict) else cell
                    if not isinstance(data, bytes) or not data:
                        raise ValueError(
                            f"Missing embedded image in {shard.name} row {index}"
                        )
                    with Image.open(io.BytesIO(data)) as image:
                        image.load()
                    digests[selected[index].sample_id] = hashlib.sha256(data).hexdigest()
            offset = stop
    return digests


def check_persian_pixel(root: Path, count: int, seed: int) -> dict[str, Any]:
    """Rank cached page rows by seed and check the selected images."""
    if count < 1:
        raise ValueError("Persian Pixel sample size must be positive")
    root = root.resolve()
    shards = sorted(
        path
        for path in root.rglob("page-*.parquet")
        if ".cache" not in path.relative_to(root).parts and path.is_file()
    )
    if not shards:
        raise ValueError(f"No cached Persian Pixel page shards under {root}")
    if len({path.name for path in shards}) != len(shards):
        raise ValueError(
            "Multiple copies of a Persian Pixel shard under the input directory"
        )

    candidates = [row for shard in shards for row in pixel_candidates(shard)]
    chosen: dict[str, PixelRow] = {}
    for candidate in sorted(candidates, key=lambda row: row.rank(seed)):
        chosen.setdefault(candidate.sample_id, candidate)
        if len(chosen) == count:
            break
    if len(chosen) != count:
        raise ValueError(
            f"Only {len(chosen)} unique page rows are available for {count} samples"
        )

    by_shard: dict[Path, dict[int, PixelRow]] = defaultdict(dict)
    for candidate in chosen.values():
        by_shard[candidate.shard][candidate.row] = candidate
    image_digests: dict[str, str] = {}
    for shard, selected in by_shard.items():
        image_digests.update(pixel_image_digests(shard, selected))

    return {
        "root": str(root),
        "source_revision": "n/v",
        "shards": [shard.relative_to(root).as_posix() for shard in shards],
        "eligible_page_rows": len(candidates),
        "sample_size": count,
        "sample_seed": seed,
        "sample": [
            {
                "sample_id": row.sample_id,
                "shard": row.shard.relative_to(root).as_posix(),
                "row": row.row,
                "image_sha256": image_digests[row.sample_id],
                "reference_sha256": row.reference_sha256,
            }
            for row in chosen.values()
        ],
    }
