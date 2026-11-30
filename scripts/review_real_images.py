#!/usr/bin/env python
"""Review a real-image manifest and record a human's clearance (D67).

The renderer will not use an image whose subject no human has cleared
(``--require-approved``), and ``scripts/fetch_real_images.py`` deliberately never sets
that flag: a script cannot look at a picture. This is the step in between.

What it does
------------
* ``--sheet`` writes a self-contained HTML contact sheet: every image embedded as a
  base64 JPEG thumbnail (so the sheet opens with no network), beside its licence,
  author, source page, upstream digest and the digest of the exact bytes on disk.
* ``--markdown`` writes the same inventory as a Markdown table for a report.
* ``--approve`` marks named images cleared and records ``approved_by`` / ``approved_on``
  on the record. ``--unapprove`` withdraws a clearance and requires the same signature.
* ``--note`` attaches the reviewer's remark to the record.

What it refuses to do
---------------------
* It never approves without ``--by``. An approval with no author is not an approval.
* It never approves a title it cannot find, and it never fuzzy-matches one: a
  near-miss that silently cleared the wrong image would defeat the gate.
* It never approves a licence. A record whose licence is outside the allow-list cannot
  exist, because ``real_images.RealImage`` refuses to be constructed (A4).
* It never approves in bulk by default. There is no ``--approve-all``: the flag exists
  so that a human looks at each picture, and a convenience flag that clears a whole
  directory at once is the same as having no gate.

Example
-------
    .venv/bin/python scripts/review_real_images.py \\
        data/interim/real_images/commons9-20261126 --sheet /tmp/real-images.html

    .venv/bin/python scripts/review_real_images.py \\
        data/interim/real_images/commons9-20261126 \\
        --approve "File:Book Shelves Trinity College Library.jpg" \\
        --by "Shahriar" --on 2026-11-26 --note "shelves, no faces, licence checked"

The manifest is rewritten in place and is git-ignored (``data/``), so nothing here is
committed.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
from datetime import date
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PIL import Image  # noqa: E402

from persdocbench.render import real_images as ri  # noqa: E402

#: Contact-sheet thumbnail size (px). Small enough that 200 images make a page a human
#: can scan, large enough to recognise a face or a mark -- which is the whole point.
THUMB = (320, 320)


def thumbnail_bytes(path: Path) -> bytes:
    """A JPEG thumbnail of one bitmap, or raise ``OSError`` if it cannot be read."""
    with Image.open(path) as handle:
        thumb = handle.convert("RGB")
        thumb.thumbnail(THUMB, Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        thumb.save(buffer, "JPEG", quality=72)
    return buffer.getvalue()


def sheet_html(manifest: ri.RealImageManifest, sheet: Path) -> str:
    rows: list[str] = []
    for domain in sorted(manifest.images):
        for img in manifest.images[domain]:
            try:
                src = manifest.resolve(img)
                data = base64.b64encode(thumbnail_bytes(src)).decode("ascii")
                embed = f'<img src="data:image/jpeg;base64,{data}" alt="">'
            except Exception as exc:  # a missing bitmap is shown, never hidden
                embed = f'<div class="missing">unreadable: {escape(str(exc))}</div>'
            state = (
                f'<span class="ok">approved {escape(img.approved_on)} '
                f"by {escape(img.approved_by)}</span>"
                if img.curator_approved
                else '<span class="pending">not cleared</span>'
            )
            note = (
                f"<p class=note>{escape(img.review_note)}</p>" if img.review_note else ""
            )
            rows.append(
                f"<figure><figcaption><b>{escape(domain)}</b></figcaption>{embed}"
                f"<figcaption class=meta>"
                f"<code>{escape(img.title)}</code><br>"
                f"{escape(img.licence)} &middot; {escape(img.author) or 'n/v'}<br>"
                f"{img.width}x{img.height} &middot; {img.sha256[:12]}&hellip;<br>"
                f'<a href="{escape(img.page_url)}">source page</a>'
                f"</figcaption>{state}{note}</figure>"
            )
    return (
        "<!doctype html><html lang=en><meta charset=utf-8>"
        "<title>real image review</title>"
        "<style>"
        "body{font:13px/1.5 system-ui,sans-serif;margin:24px;background:#fafafa}"
        "h1{font-size:18px}"
        ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:14px}"
        "figure{margin:0;padding:10px;background:#fff;border:1px solid #ddd;border-radius:6px}"
        "img{width:100%;height:auto;display:block;border-radius:3px}"
        ".meta{color:#444;word-break:break-all}"
        ".ok{color:#0a7a2f;font-weight:600}"
        ".pending{color:#a33;font-weight:600}"
        ".missing{background:#fee;color:#900;padding:20px;text-align:center}"
        ".note{margin:6px 0 0;color:#333;font-style:italic}"
        "</style>"
        f"<h1>Real-image review &mdash; {escape(str(manifest.source))}</h1>"
        f"<p>{manifest.count} image(s). Selecting one as cleared is a human decision (D67); "
        "this sheet is the surface it is made on. Nothing on this page is approved by "
        "rendering it.</p>"
        f'<div class="grid">{"".join(rows)}</div>'
        "</html>"
    )


def inventory_markdown(manifest: ri.RealImageManifest) -> str:
    lines = [
        "| domain | title | licence | author | px | bytes sha256 (12) | cleared by |",
        "|---|---|---|---|---|---|---|",
    ]
    for domain in sorted(manifest.images):
        for img in manifest.images[domain]:
            who = (
                f"{img.approved_by} {img.approved_on}".strip()
                if img.curator_approved
                else "—"
            )
            lines.append(
                f"| {domain} | {img.title} | {img.licence} | {img.author or 'n/v'} | "
                f"{img.width}x{img.height} | `{img.sha256[:12]}` | {who} |"
            )
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("manifest", help="manifest directory (or its manifest.json)")
    ap.add_argument("--sheet", help="write a self-contained HTML contact sheet here")
    ap.add_argument("--markdown", help="write a Markdown inventory here")
    ap.add_argument("--approve", nargs="+", metavar="TITLE", default=[])
    ap.add_argument("--unapprove", nargs="+", metavar="TITLE", default=[])
    ap.add_argument("--by", default="", help="who is making the decision (required)")
    ap.add_argument("--on", default=date.today().isoformat(), help="decision date (ISO)")
    ap.add_argument("--note", default="", help="reviewer's remark, kept with the record")
    ap.add_argument("--list", action="store_true", help="print every title and state")
    args = ap.parse_args()

    manifest = ri.load_manifest(args.manifest)

    if args.approve or args.unapprove:
        if not args.by:
            raise SystemExit(
                "--by is required: an approval with no author cannot be audited (D67)"
            )
        if args.approve and args.unapprove:
            raise SystemExit(
                "--approve and --unapprove are separate acts; run them apart"
            )
        manifest, changed = ri.set_clearance(
            manifest,
            args.approve or args.unapprove,
            approved=bool(args.approve),
            by=args.by,
            on=args.on,
            note=args.note,
        )
        path = ri.write_manifest(manifest, args.manifest)
        verb = "cleared" if args.approve else "clearance withdrawn for"
        print(f"{verb} {changed} image(s); wrote {path}", file=sys.stderr)

    if args.sheet:
        out = Path(args.sheet)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(sheet_html(manifest, out), encoding="utf-8")
        print(f"wrote {out}", file=sys.stderr)
    if args.markdown:
        out = Path(args.markdown)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(inventory_markdown(manifest), encoding="utf-8")
        print(f"wrote {out}", file=sys.stderr)
    if args.list or not (args.sheet or args.markdown or args.approve or args.unapprove):
        for domain in sorted(manifest.images):
            for img in manifest.images[domain]:
                state = (
                    f"cleared {img.approved_on} by {img.approved_by}"
                    if img.curator_approved
                    else "pending"
                )
                print(f"{domain:<20} {state:<34} {img.licence:<14} {img.title}")

    pending = len(manifest.unapproved())
    print(
        json.dumps(
            {
                "images": manifest.count,
                "cleared": manifest.count - pending,
                "pending": pending,
                "domains": {d: len(p) for d, p in sorted(manifest.images.items())},
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
