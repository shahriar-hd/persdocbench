"""Cosine retrieval over source descriptions and bilingual document metadata."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from persdocbench.content.figures import allowed_kinds, english_text, figure_kind

from .real_images import RealImage


def query_for(record: dict[str, Any]) -> str:
    return next(iter(slot_queries(record).values()), "")


def slot_queries(record: dict[str, Any]) -> dict[int, str]:
    """Search independently for each photo requested in the document."""
    title = english_text(record.get("title_en"))
    if not title or "photo" not in allowed_kinds(str(record.get("domain") or "")):
        return {}
    result = {}
    for index, block in enumerate(record.get("blocks") or []):
        if block.get("type") == "figure" and figure_kind(block) == "photo":
            description = english_text(block.get("description_en") or block.get("caption_en"))
            if description:
                result[index] = f"{title}. {description}"
    return result


def indexed_text(image: RealImage) -> str:
    title = image.title.removeprefix("File:").rsplit(".", 1)[0]
    return f"{title}. {image.description}"


def query_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def image_key(image: RealImage) -> str:
    return query_hash(f"{image.identity}\n{image.sha256}\n{indexed_text(image)}")


def normalized(vectors: Any) -> NDArray[np.float32]:
    array = np.asarray(vectors, dtype=np.float32)
    if array.ndim != 2 or not all(array.shape) or not np.isfinite(array).all():
        raise ValueError("embeddings must be a finite nonempty matrix")
    lengths = np.linalg.norm(array, axis=1, keepdims=True)
    if (lengths == 0).any() or not np.isfinite(lengths).all():
        raise ValueError("embeddings must have finite nonzero norms")
    return cast(NDArray[np.float32], array / lengths)


@dataclass(frozen=True)
class ImageIndex:
    model: str
    keys: tuple[str, ...]
    vectors: NDArray[np.float32]

    def __post_init__(self) -> None:
        if len(self.keys) != len(self.vectors) or len(set(self.keys)) != len(self.keys):
            raise ValueError("image index IDs must be unique and aligned with embeddings")

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".npz.tmp")
        with temporary.open("wb") as handle:
            np.savez_compressed(
                handle, model=self.model, keys=self.keys, vectors=self.vectors
            )
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path) -> ImageIndex:
        with np.load(path, allow_pickle=False) as data:
            return cls(
                str(data["model"].item()),
                tuple(data["keys"].tolist()),
                normalized(data["vectors"]),
            )

    def search(
        self,
        queries: Any,
        *,
        limit: int,
        minimum: float,
    ) -> list[list[tuple[str, float]]]:
        result = []
        vectors = normalized(queries)
        count = min(limit, len(self.keys))
        if count <= 0:
            return [[] for _ in vectors]
        for offset in range(0, len(vectors), 32):
            batch = np.clip(vectors[offset:offset + 32] @ self.vectors.T, -1.0, 1.0)
            for scores in batch:
                threshold = max(minimum, float(np.partition(scores, len(scores) - count)[-count]))
                keep = np.flatnonzero(scores >= threshold)
                ranked = keep[np.argsort(-scores[keep], kind="stable")[:count]]
                result.append([(self.keys[int(index)], float(scores[index])) for index in ranked])
        return result
