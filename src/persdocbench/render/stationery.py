"""Fictional marks and letter furniture for synthetic documents."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def write_logo(path: Path, rng: np.random.Generator) -> str:
    variants = ("orbit", "tiles", "ribbon", "sunburst", "arch", "facet")
    kind = variants[int(rng.integers(len(variants)))]
    palette = (("#163a51", "#2d948d"), ("#553e74", "#bc6f58"), ("#294438", "#cba04c"))
    ink, accent = palette[int(rng.integers(len(palette)))]
    image = Image.new("RGBA", (186, 186))
    draw = ImageDraw.Draw(image)
    if kind == "orbit":
        draw.ellipse((27, 27, 159, 159), outline=ink, width=16)
        draw.ellipse((13, 13, 55, 55), fill=accent)
        draw.ellipse((70, 70, 115, 115), fill=accent)
    elif kind == "tiles":
        for index in range(4):
            x, y = 25 + index % 2 * 73, 25 + index // 2 * 73
            draw.rounded_rectangle((x, y, x + 62, y + 62), radius=10, fill=ink if index % 3 else accent)
    elif kind == "ribbon":
        draw.polygon([(25, 41), (75, 19), (149, 61), (149, 152), (109, 167), (109, 87)], fill=ink)
        draw.polygon([(25, 75), (61, 94), (61, 151), (25, 169)], fill=accent)
    elif kind == "sunburst":
        for index in range(8):
            angle = index * math.pi / 4
            draw.line([(93 + 42 * math.cos(angle), 93 + 42 * math.sin(angle)), (93 + 75 * math.cos(angle), 93 + 75 * math.sin(angle))], fill=ink, width=10)
        draw.ellipse((64, 64, 122, 122), fill=accent)
    elif kind == "arch":
        draw.arc((28, 25, 158, 157), 180, 360, fill=ink, width=14)
        draw.line((35, 91, 35, 150, 151, 150, 151, 91), fill=ink, width=14)
        draw.arc((52, 54, 134, 137), 180, 360, fill=accent, width=11)
    else:
        draw.polygon([(93, 18), (169, 62), (169, 129), (93, 171), (17, 129), (17, 62)], fill=ink)
        draw.polygon([(34, 70), (93, 104), (150, 70), (93, 39)], fill=accent)
    image.save(path)
    return kind


def write_stamp(path: Path, rng: np.random.Generator) -> dict[str, Any]:
    kind = ("round", "oval", "rectangle")[int(rng.integers(3))]
    size = (300, 300) if kind == "round" else (330, 215)
    alpha = Image.new("L", size)
    draw = ImageDraw.Draw(alpha)
    width, height = size
    for inset, stroke in ((17, 7), (29, 3)):
        bounds = (inset, inset, width - inset, height - inset)
        if kind == "rectangle":
            draw.rounded_rectangle(bounds, radius=19, outline=220, width=stroke)
        else:
            draw.ellipse(bounds, outline=220, width=stroke)
    cx, cy = width // 2, height // 2
    draw.line((cx - 64, cy + 23, cx + 64, cy + 23), fill=190, width=3)
    for shift in (-48, 0, 48):
        draw.regular_polygon((cx + shift, cy - 15, 19), n_sides=4, rotation=45, fill=210)
    grain = Image.fromarray(rng.integers(10, 256, (height, width), dtype=np.uint8)).filter(ImageFilter.GaussianBlur(1.1))
    coverage = np.asarray(alpha, dtype=np.float32) * np.clip(np.asarray(grain) / 160, 0.12, 1.0)
    alpha = Image.fromarray(coverage.astype(np.uint8))
    angle = float(rng.uniform(-13, 13))
    image = Image.new("RGBA", size, (34, 54, 122, 0))
    image.putalpha(alpha)
    image.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True).save(path)
    return {"shape": kind, "angle_deg": round(angle, 2), "source": "synthetic"}
