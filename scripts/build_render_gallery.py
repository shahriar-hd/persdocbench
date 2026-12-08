#!/usr/bin/env python
"""Turn a Gate-4 render directory into a page-by-page review sheet.

A rendering matrix is approved by looking at pages, not by reading numbers, so
this script reads ``index.json`` + ``recipes.jsonl`` from a render directory and
writes

* ``gallery.html`` -- every unit as a row of P0 / P1a / P1b, with the realised
  degradation parameters and the recipe underneath each image;
* ``GALLERY.md`` -- the same rows as a Markdown table plus the effect census, for
  review inside an editor or a terminal;
* ``summary.json`` -- counts a reviewer can quote (pages, per-condition effect
  occurrence, font and template usage, validation failures, spilled pages).

Every number in the summary is read from the recipe the renderer wrote, so the
review sheet cannot disagree with the artefact.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CONDITION_LABEL = {
    "P0": "P0 · born-digital render",
    "P1a": "P1a · simulated scanner",
    "P1b": "P1b · simulated camera",
    "P2": "P2 · physical capture",
}


def load(render_dir: Path) -> tuple[list[dict], list[dict]]:
    index = json.loads((render_dir / "index.json").read_text(encoding="utf-8"))
    recipes = [
        json.loads(line)
        for line in (render_dir / "recipes.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    return index, recipes


def _effects(recipe: dict) -> str:
    parts = []
    for effect in recipe["augmentation"]["effects"]:
        name = effect["effect"]
        if effect.get("applied"):
            params = ", ".join(
                f"{k}={v}" for k, v in sorted((effect.get("params") or {}).items())
            )
            parts.append(f"{name}({params})" if params else name)
        else:
            parts.append(f"~{name}")
    return " · ".join(parts) if parts else "identity"


def summary(index: list[dict], recipes: list[dict]) -> dict:
    by_condition: dict[str, Counter] = defaultdict(Counter)
    applied: dict[str, Counter] = defaultdict(Counter)
    for recipe in recipes:
        condition = recipe["condition"]
        by_condition[condition]["images"] += 1
        by_condition[condition]["effective_dpi"] += int(recipe["geometry"]["dpi"])
        by_condition[condition]["grayscale"] += recipe["image"]["colour"] == "grayscale"
        by_condition[condition]["validation_ok"] += bool(recipe["validation"].get("ok"))
        for effect in recipe["augmentation"]["effects"]:
            if effect.get("applied"):
                applied[condition][effect["effect"]] += 1
    conditions = {}
    for condition, counter in sorted(by_condition.items()):
        n = counter["images"] or 1
        conditions[condition] = {
            "images": counter["images"],
            "mean_effective_dpi": round(counter["effective_dpi"] / n, 1),
            "grayscale": counter["grayscale"],
            "validation_ok": counter["validation_ok"],
            "effect_occurrence": dict(sorted(applied[condition].items())),
        }
    return {
        "units": len(index),
        "images": len(recipes),
        "conditions": conditions,
        "domains": dict(sorted(Counter(row["domain"] for row in index).items())),
        "templates": dict(sorted(Counter(row["template"] for row in index).items())),
        "page_sizes": dict(sorted(Counter(row["size"] for row in index).items())),
        "fonts": dict(sorted(Counter(row["family"] for row in index).items())),
        "colour_modes": dict(sorted(Counter(row["colour"] for row in index).items())),
        "spilled_units": [row["unit_id"] for row in index if row["spilled_pages"]],
        "fit_attempts": dict(
            sorted(Counter(row["fit_attempts"] for row in index).items())
        ),
        "figure_slots": sum(row["figure_slots"] for row in index),
        "figure_documents": sum(
            row.get("figure_source", "none") != "none" for row in index
        ),
        "vqa_documents": sum(bool(row.get("questions")) for row in index),
        "vqa_questions": sum(len(row.get("questions") or []) for row in index),
        "figure_source": dict(
            sorted(
                Counter(
                    r["content_link"]["figure_source"]
                    for r in recipes
                    if r["condition"] == "P0"
                ).items()
            )
        ),
    }


def gallery_md(
    render_dir: Path, index: list[dict], recipes: list[dict], summ: dict
) -> str:
    rel = render_dir.relative_to(ROOT) if render_dir.is_relative_to(ROOT) else render_dir
    lines = [
        "# Gate-4 render gallery",
        "",
        f"Rendered from `{rel}`. {summ['units']} documents × "
        f"{len(summ['conditions'])} conditions = {summ['images']} images.",
        "",
        "Review question for each row: **is P1a still readable by a human, and is P1b "
        "still a page a phone camera could have taken?**",
        "",
        "## Census",
        "",
        "| condition | images | mean effective dpi | greyscale | validation ok |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for condition, spec in summ["conditions"].items():
        lines.append(
            f"| {CONDITION_LABEL.get(condition, condition)} | {spec['images']} | "
            f"{spec['mean_effective_dpi']} | {spec['grayscale']} | "
            f"{spec['validation_ok']}/{spec['images']} |"
        )
    lines += ["", "| condition | effect | images where applied |", "| --- | --- | ---: |"]
    for condition, spec in summ["conditions"].items():
        for effect, count in spec["effect_occurrence"].items():
            lines.append(f"| {condition} | {effect} | {count}/{spec['images']} |")
    lines += [
        "",
        f"Page sizes: {summ['page_sizes']}",
        "",
        f"Fit ladder attempts (1 = first rung): {summ['fit_attempts']} "
        f"· spilled units: {summ['spilled_units'] or 'none'}",
        "",
        f"Fonts used ({len(summ['fonts'])}): " + ", ".join(summ["fonts"]),
        "",
        f"Figure slots: {summ['figure_slots']} · figure provenance: {summ['figure_source']}",
        "",
        "## Pages",
        "",
        "| document | domain | template | size | font | P0 | P1a | P1b |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in index:
        cells = []
        for condition in ("P0", "P1a", "P1b"):
            rel_img = f"pages/{condition}/{row['unit_id']}_p0.png"
            if (render_dir / rel_img).exists():
                cells.append(f"[{condition}]({rel_img})")
            else:
                cells.append("n/a")
        lines.append(
            f"| `{row['unit_id']}` | {row['domain']} | {row['template']} | {row['size']} | "
            f"{row['family']} | " + " | ".join(cells) + " |"
        )
    lines += ["", "## Realised degradation, page by page", ""]
    for row in index:
        lines.append(
            f"**`{row['unit_id']}`** ({row['domain']}, {row['template']}, {row['size']})"
        )
        lines.append("")
        for recipe in row["recipes"]:
            lines.append(f"- {recipe['condition']}: {_effects(recipe)}")
        lines.append("")
    return "\n".join(lines) + "\n"


def gallery_html(render_dir: Path, index: list[dict], summ: dict) -> str:
    out = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        "<title>Gate-4 render gallery</title><style>",
        "body{font-family:system-ui,sans-serif;margin:0;padding:16px;background:#fafafa}",
        "h1{font-size:20px}h2{font-size:15px;margin:20px 0 6px}",
        ".row{background:#fff;border:1px solid #ddd;border-radius:6px;padding:8px;margin:10px 0}",
        ".hdr{font-size:13px;color:#333;margin-bottom:6px}",
        "nav{display:flex;flex-wrap:wrap;gap:7px 14px;margin:18px 0}",
        ".imgs{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:8px}",
        ".cell img{width:100%;height:auto;max-height:75vh;object-fit:contain;"
        "border:1px solid #bbb;background:#fff;box-sizing:border-box}",
        ".cap{font-size:11px;color:#555;margin-top:2px}",
        "details{font-size:11px;color:#444;margin-top:4px}",
        ".vqa{margin-top:10px;border-top:1px solid #ddd;padding:8px 4px;font-size:14px}",
        ".vqa>summary{cursor:pointer;font-weight:650}.qa{padding:6px 10px;background:#f5f7f8;"
        "border-radius:6px;margin:6px 0;line-height:1.65}.qa p{margin:2px 0}"
        ".qa dd{margin:2px 0}.qa-evidence{font-size:12px;max-width:85ch}",
        "code{background:#f0f0f0;padding:0 3px}",
        "</style></head><body>",
        f"<h1>Gate-4 render gallery — {summ['units']} documents × "
        f"{len(summ['conditions'])} conditions = {summ['images']} images</h1>",
        f"<p>{summ['figure_documents']} of {summ['units']} documents contain a figure.</p>",
        f"<p>{summ['vqa_questions']} VQA questions across {summ['vqa_documents']} documents.</p>",
        "<p>Approve or reject the matrix in <code>configs/content/rendering_v1.yaml</code>. "
        "For each row: is P1a still readable, and is P1b still a page a camera could take?</p>",
    ]
    if (render_dir / "nvidia-vqa.jsonl").is_file():
        out.append("<p><a href='nvidia-vqa.jsonl'>NVIDIA VQA responses and accepted questions (JSONL)</a></p>")
    for condition, spec in summ["conditions"].items():
        out.append(
            f"<p><b>{escape(CONDITION_LABEL.get(condition, condition))}</b>: "
            f"{spec['images']} images · mean effective dpi {spec['mean_effective_dpi']} · "
            f"greyscale {spec['grayscale']} · validation ok "
            f"{spec['validation_ok']}/{spec['images']}</p>"
        )
    counts = Counter(row["domain"] for row in index)
    out.append("<nav aria-label='Categories'>")
    for domain, count in sorted(counts.items()):
        tag = escape(domain)
        out.append(f"<a href='#category-{tag}'>{tag.replace('_', ' ')} ({count})</a>")
    out.append("</nav>")
    last_domain = None
    for row in sorted(index, key=lambda item: (item["domain"], item["unit_id"])):
        if row["domain"] != last_domain:
            last_domain = row["domain"]
            tag = escape(last_domain)
            out.append(f"<h2 id='category-{tag}'>{tag.replace('_', ' ')}</h2>")
        out.append("<div class='row'>")
        out.append(
            f"<div class='hdr'><code>{escape(row['unit_id'])}</code> · {escape(row['domain'])}"
            f" · {escape(row['template'])} · {escape(row['size'])} · {escape(row['family'])}"
            f" ({escape(row['font_role'])}) · {row['font_pt']}pt · fit attempts"
            f" {row['fit_attempts']} · figure slots {row['figure_slots']}</div>"
        )
        if (fill := row.get("occupied_fraction")) is not None:
            detail = " · text expansion queued" if row.get("needs_more_text") else ""
            if row.get("canvas_compacted"):
                detail += " · canvas shortened"
            out.append(f"<div class='cap'>Content fill {fill:.0%} · {row.get('figure_files', 0)} figures{detail}</div>")
        if row.get("html"):
            out.append(
                f"<p class='cap'><a href='{escape(row['html'])}'>HTML source</a></p>"
            )
        if row.get("overlay"):
            out.append(f"<p class='cap'><a href='{escape(row['overlay'])}'>Layout and line overlay</a></p>")
        out.append("<div class='imgs'>")
        for recipe in row["recipes"]:
            src = f"pages/{recipe['condition']}/{row['unit_id']}_p0.png"
            width, height = recipe["image"]["width"], recipe["image"]["height"]
            description = escape(f"{row['unit_id']} {recipe['condition']}")
            out.append("<div class='cell'>")
            out.append(
                f"<a href='{escape(src)}'><img src='{escape(src)}' alt='{description}' "
                f"width='{width}' height='{height}' loading='lazy'></a>"
            )
            out.append(
                f"<div class='cap'>{escape(recipe['condition'])} · "
                f"{recipe['geometry']['dpi']} dpi · {recipe['image']['colour']} · "
                f"{recipe['image']['width']}×{recipe['image']['height']}</div>"
            )
            if annotation := recipe.get("annotation_file"):
                counts = recipe["annotation_counts"]
                out.append(f"<p class='cap'><a href='{escape(annotation)}'>Annotation JSON</a> · {counts['blocks']} blocks · {counts['lines']} lines</p>")
            out.append("<details><summary>realised degradation</summary><ul>")
            for effect in recipe["augmentation"]["effects"]:
                state = "applied" if effect.get("applied") else "not applied"
                params = escape(
                    json.dumps(effect.get("params") or {}, ensure_ascii=False)
                )
                out.append(
                    f"<li><code>{escape(effect['effect'])}</code> — {state} {params}</li>"
                )
            out.append("</ul></details>")
            out.append("</div>")
        out.append("</div>")
        out.extend(vqa_preview(row.get("questions") or []))
        out.append("</div>")
    out.append("</body></html>")
    return "\n".join(out)


def vqa_preview(items: list[dict]) -> list[str]:
    if not items:
        return ["<p class='cap'>No VQA questions for this page.</p>"]
    out = [f"<details class='vqa'><summary>VQA preview ({len(items)})</summary>"]
    for item in items:
        question = escape(str(item.get("question") or ""))
        raw_answer = item.get("answer_raw", item.get("answer"))
        answer = escape(str(raw_answer) if raw_answer is not None else "")
        review = escape(str(item.get("review_status") or "n/v"))
        source = "Page-derived question"
        if item.get("generation_source") == "llm":
            model = escape(str(item.get("question_model") or "n/v"))
            source = f"Model question · <code>{model}</code>"
        answer_type = escape(str(item.get("answer_type") or "n/v"))
        out.append(
            f"<article class='qa' lang='fa' dir='rtl'><p><strong>{question}</strong></p>"
            f"<p><span>پاسخ</span> <bdi>{answer}</bdi></p>"
            f"<p class='cap' lang='en' dir='ltr'>{source} · {answer_type} · <code>{review}</code></p>"
        )
        if item.get("evidence"):
            out.append("<details class='qa-evidence'><summary>شواهد در صفحه</summary><dl>")
            for evidence in item["evidence"]:
                block_id = escape(str(evidence["block_id"]))
                fragments = " · ".join(escape(str(fragment)) for fragment in evidence["fragments"])
                out.append(f"<dt><code>{block_id}</code></dt><dd>{fragments}</dd>")
            out.append("</dl></details>")
        out.append("</article>")
    out.append("</details>")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--render", required=True, help="a directory written by render_pages.py"
    )
    args = ap.parse_args(argv)
    render_dir = Path(args.render)
    if not render_dir.is_absolute():
        render_dir = ROOT / render_dir
    index, recipes = load(render_dir)
    summ = summary(index, recipes)
    (render_dir / "summary.json").write_text(
        json.dumps(summ, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (render_dir / "GALLERY.md").write_text(
        gallery_md(render_dir, index, recipes, summ), encoding="utf-8"
    )
    (render_dir / "gallery.html").write_text(
        gallery_html(render_dir, index, summ), encoding="utf-8"
    )
    print(
        json.dumps(
            {k: summ[k] for k in ("units", "images", "spilled_units", "page_sizes")},
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"\nwrote {render_dir}/gallery.html, GALLERY.md, summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
