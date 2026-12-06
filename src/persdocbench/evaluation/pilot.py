"""Offline preflight and run plan for the Persian benchmark pilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]

from .pilot_data import check_persian_pixel, check_render, file_sha256

PROFILE = Path("configs/benchmark/pilot_v1.yaml")
ANNOTATIONS = Path("schemas/annotations.schema.json")


def markdown_report(plan: dict[str, Any]) -> str:
    lines = ["# Persian benchmark pilot — dry run", ""]
    if render := plan["datasets"]["render"]:
        capture_counts = ", ".join(
            f"{key} {value} images" for key, value in render["images_by_capture"].items()
        )
        lines.append(
            f"Rendered input checked (T4) — {render['documents']} documents, "
            f"{render['images']} images ({capture_counts})."
        )
    else:
        lines.append("Rendered input — awaiting server path.")
    if pixel := plan["datasets"]["persian_pixel"]:
        lines.append(
            f"Persian Pixel checked (T4) — {pixel['sample_size']} selected OCR pages "
            f"from {pixel['eligible_page_rows']} page rows in staged shards."
        )
    else:
        lines.append(
            f"Persian Pixel — {plan['pixel_target']['sample_size']} OCR pages proposed, "
            "awaiting server path."
        )
    lines += [
        "",
        "VQA scoring requires human-reviewed answers and a prompt-echo check.",
        "",
        "| Model | Phase | Persian OCR (T4 docs) | Render tasks | Persian Pixel |",
        "| --- | --- | --- | --- | --- |",
    ]
    for model in plan["models"]:
        tasks = ", ".join(model["tasks"])
        if model["phase"] == "held":
            tasks = f"Held ({tasks})"
        pixel_task = (
            "OCR" if model["phase"] != "held" and "ocr" in model["tasks"] else "—"
        )
        title = model["checkpoint"] or model["id"]
        source = model.get("source") or f"https://huggingface.co/{model['checkpoint']}"
        lines.append(
            f"| [{title}]({source}) | {model['phase']} | {model['persian']} | {tasks} | {pixel_task} |"
        )
    lines += [
        "",
        "## Metric definitions",
        "",
        "| Task | Metric | Scale and unit | Direction | Variant | Aggregation |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for task, metrics in plan["metrics"].items():
        for metric in metrics:
            variants = ", ".join(metric.get("variants", [])) or "—"
            aggregation = ", ".join(metric["aggregation"])
            direction = "↓" if metric["direction"] == "lower" else "↑"
            lines.append(
                f"| {task} | {metric['name']} | {metric['unit']} | "
                f"{direction} | {variants} | {aggregation} |"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--check", action="store_true", help="validate staged dataset inputs"
    )
    action.add_argument(
        "--dry-run", action="store_true", help="show model and metric plan"
    )
    parser.add_argument(
        "--render", type=Path, help="server directory with the render export"
    )
    parser.add_argument(
        "--persian-pixel", type=Path, help="server directory with page shards"
    )
    parser.add_argument("--config", type=Path, default=PROFILE)
    parser.add_argument("--annotation-schema", type=Path, default=ANNOTATIONS)
    parser.add_argument(
        "--model", action="append", help="restrict the dry run to a model ID"
    )
    parser.add_argument(
        "--sample-size", type=int, help="override the Persian Pixel page count"
    )
    parser.add_argument(
        "--seed", type=int, help="override the Persian Pixel sampling seed"
    )
    parser.add_argument("--format", choices=["json", "markdown"], default="json")
    args = parser.parse_args(argv)
    if args.check and (
        not (args.render or args.persian_pixel) or args.model or args.format != "json"
    ):
        parser.error(
            "--check requires an input path and emits JSON. Use --dry-run for model selection."
        )

    try:
        profile = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        pixel_target = profile["pixel"].copy()
        if args.sample_size is not None:
            pixel_target["sample_size"] = args.sample_size
        if pixel_target["sample_size"] < 1:
            raise ValueError("Persian Pixel sample size must be positive")
        if args.seed is not None:
            pixel_target["seed"] = args.seed

        available = profile["models"]
        unknown = set(args.model or ()) - available.keys()
        if unknown:
            raise ValueError(f"Unknown pilot model IDs: {', '.join(sorted(unknown))}")
        models = [
            {"id": key, **model}
            for key, model in available.items()
            if not args.model or key in args.model
        ]
        datasets = {
            "render": (
                check_render(
                    args.render, args.annotation_schema, profile["render_conditions"]
                )
                if args.render
                else None
            ),
            "persian_pixel": (
                check_persian_pixel(
                    args.persian_pixel, pixel_target["sample_size"], pixel_target["seed"]
                )
                if args.persian_pixel
                else None
            ),
        }
        plan = {
            "mode": "check" if args.check else "dry_run",
            "profile": profile["id"],
            "profile_sha256": file_sha256(args.config),
            "datasets": datasets,
            "pixel_target": pixel_target,
        }
        if not args.check:
            plan.update(
                models=models,
                metrics=profile["metrics"],
                references=profile["references"],
                uncertainty=profile["uncertainty"],
                vqa_scoring="pending_review_and_prompt_echo_check",
            )
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
        parser.error(str(exc))

    if args.format == "markdown":
        print(markdown_report(plan))
    else:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
