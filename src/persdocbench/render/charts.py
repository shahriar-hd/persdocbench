"""Chart figures drawn as real charts, at a controlled scale.

A chart on a synthetic page is an **illustration**, never a measurement: its values
come from a seeded random walk, its axis labels are Latin letters and digits only
(text inside a bitmap never carries shaping-dependent Persian), and every recipe
records it as ``generated_illustration``. What this module fixes is realism — a
column chart with no axis, no ticks and no legend reads as a placeholder, and a
model evaluated on such pages is being tested on a drawing.

Scale is bounded on purpose. Each chart is rendered into an exact pixel box, the
axis limits are derived from the data with explicit headroom, and the tick count is
fixed, so a series with a large spread cannot spill its labels out of the box or
shrink the plot area to a sliver.

matplotlib is imported **inside** the functions: it is a render-only dependency, and
the rest of the package (and CI, which does not install render extras) must stay
importable without it.
"""

from __future__ import annotations

import zlib
from typing import Any

import numpy as np
from PIL import Image

#: Chart kinds. Persian-language request (2026-11-24) names exactly these families.
CHART_KINDS: tuple[str, ...] = (
    "line",
    "area",
    "area_stacked",
    "area_100",
    "pie",
    "doughnut",
    "xy",
    "combo",
    "column",
    "column_stacked",
    "bar",
    "bar_stacked",
)

#: Ink palette that keeps the charts looking printed rather than neon.
PALETTE: tuple[str, ...] = (
    "#2b5d8c",
    "#c1663a",
    "#4b8b5a",
    "#8a6d3b",
    "#6b4b8a",
    "#b03a48",
    "#3b7f8a",
)

#: Latin-only label vocabulary: chart labels are strings, never shaped text.
SERIES_LABELS: tuple[str, ...] = ("A", "B", "C", "D", "E")
CATEGORY_LABELS: tuple[str, ...] = ("Q1", "Q2", "Q3", "Q4", "Q5", "Q6")
PIE_LABELS: tuple[str, ...] = ("North", "South", "East", "West", "Centre")
UNIT_LABELS: tuple[str, ...] = ("index", "score", "rate", "cost", "count")


def _rng(kind: str, seed: int) -> np.random.Generator:
    tag = zlib.crc32(f"chart|{kind}".encode())
    return np.random.default_rng([int(seed) & 0xFFFFFFFF, tag & 0xFFFFFFFF])


def _headroom(values: np.ndarray) -> float:
    """A padded upper limit: bars reach ~85 % of the plot, never the frame."""
    top = float(np.max(values)) if values.size else 1.0
    return top / 0.85 if top > 0 else 1.0


def _style_axes(ax: Any, *, ylab: str) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=7)
    ax.set_ylabel(ylab, fontsize=7)


def chart_image(kind: str, *, seed: int, width: int, height: int) -> Image.Image:
    """Render one chart of ``kind`` into exactly ``width`` x ``height`` pixels.

    A request smaller than a chart can be drawn in is clamped rather than raised: the
    caller asked for a figure of *some* size, and a legible minimum beats a crash in a
    long render. A figure that is too small to read is still a figure a reader can see is
    there, whereas a failed page loses the unit entirely.
    """
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    if kind not in CHART_KINDS:
        raise ValueError(f"unknown chart kind {kind!r}")
    width = max(32, int(width))
    height = max(32, int(height))
    rng = _rng(kind, seed)
    dpi = 100
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    n_series = int(rng.integers(1, 3)) if kind not in {"pie", "doughnut"} else 1
    n_points = int(rng.integers(5, 10))
    # Categorical charts draw their tick labels from a fixed Latin vocabulary; keep
    # the category count inside it so ticks and labels cannot disagree (matplotlib
    # raises when they do, and a chart with wrapped labels is not one we want).
    if kind.startswith(("bar", "column")):
        n_points = int(rng.integers(4, len(CATEGORY_LABELS) + 1))
    x = np.arange(1, n_points + 1)
    series = [
        np.abs(np.cumsum(rng.normal(0.0, 0.6, size=n_points))) + rng.uniform(0.4, 2.0)
        for _ in range(n_series)
    ]
    ylab = UNIT_LABELS[int(rng.integers(0, len(UNIT_LABELS)))]
    colours = list(PALETTE)
    rng.shuffle(colours)

    if kind in {"pie", "doughnut"}:
        ax = fig.add_subplot(111)
        n = 5
        shares = np.abs(rng.normal(1.0, 0.45, size=n)) + 0.2
        shares = shares / shares.sum()
        labels = list(PIE_LABELS[:n])
        wedges, _texts, _auto = ax.pie(
            shares,
            labels=labels,
            autopct="%1.0f%%",
            textprops={"fontsize": 7},
            colors=colours[:n],
            startangle=float(rng.uniform(0, 360)),
        )
        for wedge in wedges:
            wedge.set_edgecolor("#ffffff")
            wedge.set_linewidth(0.8)
        if kind == "doughnut":
            ax.add_artist(Circle((0, 0), 0.55, color="#ffffff"))
        ax.set_aspect("equal")
    elif kind == "xy":
        ax = fig.add_subplot(111)
        for i, ys in enumerate(series):
            xs = np.arange(ys.size) + rng.normal(0, 0.05, size=ys.size)
            ax.scatter(xs, ys, s=12, color=colours[i], label=SERIES_LABELS[i])
            if rng.random() < 0.6:
                coef = np.polyfit(xs, ys, 1)
                ax.plot(
                    xs,
                    np.polyval(coef, xs),
                    color=colours[i],
                    linewidth=1.2,
                    linestyle="--",
                )
        _style_axes(ax, ylab=ylab)
        ax.set_xlabel("index", fontsize=7)
        if len(series) > 1:
            ax.legend(fontsize=6, frameon=False)
        ax.set_ylim(0, _headroom(np.concatenate(series)))
    elif kind in {"area", "area_stacked", "area_100"}:
        ax = fig.add_subplot(111)
        stack = np.vstack(series)
        if kind == "area_100":
            stack = stack / stack.sum(axis=0, keepdims=True) * 100.0
            ylab = "percent"
        if kind in {"area_stacked", "area_100"}:
            ax.stackplot(
                x,
                *[stack[i] for i in range(stack.shape[0])],
                labels=[SERIES_LABELS[i] for i in range(stack.shape[0])],
                colors=colours[: stack.shape[0]],
                alpha=0.85,
            )
            top = _headroom(stack.sum(axis=0)) if kind == "area_stacked" else 110.0
            if stack.shape[0] > 1:
                ax.legend(fontsize=6, frameon=False)
        else:
            for i in range(stack.shape[0]):
                ax.fill_between(
                    x,
                    stack[i],
                    color=colours[i],
                    alpha=0.55,
                    label=SERIES_LABELS[i],
                )
            top = _headroom(stack)
            if stack.shape[0] > 1:
                ax.legend(fontsize=6, frameon=False)
        ax.set_xlim(1, n_points)
        ax.set_ylim(0, top)
        _style_axes(ax, ylab=ylab)
    elif kind == "combo":
        ax = fig.add_subplot(111)
        bars = series[0]
        line = (
            series[1] if len(series) > 1 else np.abs(rng.normal(1.0, 0.4, size=n_points))
        )
        ax.bar(x, bars, width=0.55, color=colours[0], label=SERIES_LABELS[0])
        ax.set_ylim(0, _headroom(bars))
        _style_axes(ax, ylab=ylab)
        ax2 = ax.twinx()
        ax2.plot(x, line, color=colours[1], marker="o", markersize=3, linewidth=1.4)
        ax2.set_ylim(0, _headroom(line))
        ax2.tick_params(labelsize=7)
        ax2.spines["top"].set_visible(False)
        ax2.set_ylabel("rate", fontsize=7)
    elif kind in {"column", "column_stacked", "bar", "bar_stacked"}:
        ax = fig.add_subplot(111)
        stack = np.vstack(series)
        horizontal = kind.startswith("bar")
        stacked = kind.endswith("stacked")
        if stacked:
            if horizontal:
                left = np.zeros(n_points)
                for i in range(stack.shape[0]):
                    ax.barh(
                        x,
                        stack[i],
                        left=left,
                        color=colours[i],
                        height=0.6,
                        label=SERIES_LABELS[i],
                    )
                    left = left + stack[i]
            else:
                bottom = np.zeros(n_points)
                for i in range(stack.shape[0]):
                    ax.bar(
                        x,
                        stack[i],
                        bottom=bottom,
                        color=colours[i],
                        width=0.55,
                        label=SERIES_LABELS[i],
                    )
                    bottom = bottom + stack[i]
            top = _headroom(stack.sum(axis=0))
            if stack.shape[0] > 1:
                ax.legend(fontsize=6, frameon=False)
        else:
            # `bar_w`, not `width`: the function parameter `width` is the output
            # pixel width, and shadowing it made the final resize fail (measured).
            bar_w = 0.8 / stack.shape[0]
            offsets = (np.arange(stack.shape[0]) - (stack.shape[0] - 1) / 2) * bar_w
            for i in range(stack.shape[0]):
                if horizontal:
                    ax.barh(
                        x + offsets[i],
                        stack[i],
                        height=bar_w,
                        color=colours[i],
                        label=SERIES_LABELS[i],
                    )
                else:
                    ax.bar(
                        x + offsets[i],
                        stack[i],
                        width=bar_w,
                        color=colours[i],
                        label=SERIES_LABELS[i],
                    )
            top = _headroom(stack)
            if stack.shape[0] > 1:
                ax.legend(fontsize=6, frameon=False)
        if horizontal:
            ax.set_xlim(0, top)
            ax.set_yticks(x)
            ax.set_yticklabels(list(CATEGORY_LABELS[:n_points]))
        else:
            ax.set_ylim(0, top)
            ax.set_xticks(x)
            ax.set_xticklabels(list(CATEGORY_LABELS[:n_points]), fontsize=7)
        _style_axes(ax, ylab=ylab)
    else:  # line
        ax = fig.add_subplot(111)
        for i, ys in enumerate(series):
            ax.plot(
                x,
                ys,
                color=colours[i],
                linewidth=1.6,
                marker="o",
                markersize=3,
                label=SERIES_LABELS[i],
            )
        ax.set_xlim(1, n_points)
        ax.set_ylim(0, _headroom(np.concatenate(series)))
        _style_axes(ax, ylab=ylab)
        if len(series) > 1:
            ax.legend(fontsize=6, frameon=False)

    fig.tight_layout(pad=0.4)
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)  # type: ignore[attr-defined]
    plt.close(fig)
    img = Image.fromarray(rgba[:, :, :3], "RGB")
    if img.size != (int(width), int(height)):
        img = img.resize((int(width), int(height)), Image.Resampling.LANCZOS)
    return img
