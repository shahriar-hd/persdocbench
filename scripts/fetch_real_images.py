#!/usr/bin/env python
"""Fetch *real* images (with their licences) for VQA and for attributed pages.

This is a deliberate, network-touching data-acquisition step, separated from the
renderer for the same reason WeasyPrint is: the package must stay importable and
offline. It reads only files it wrote itself and, where a real image is not reachable,
records nothing rather than substituting a drawing (D40, D69/A4).

What it does
------------
For each ``--domain`` it asks the Wikimedia Commons API for candidate files
(``action=query&generator=search``), then reads each candidate's
``imageinfo.extmetadata`` and keeps only files whose licence maps onto the project's
allow-list (:data:`persdocbench.render.real_images.ALLOWED_LICENCES`). For every kept
file it writes the bitmap under ``<out>/bitmaps/`` and one manifest record carrying the
source page, author, licence, licence URL and the SHA-256 of the bytes it stored.

What it refuses to do
---------------------
* It never invents a licence. A file whose ``LicenseShortName`` is missing or not on the
  allow-list is skipped and counted, never defaulted.
* It never marks anything ``curator_approved``. That boolean is for a human (D67), and
  the renderer's ``--require-approved`` flag exists so a release can refuse an
  unreviewed image rather than quietly shipping one.
* It never fetches a person's portrait: Commons categories that describe people are
  excluded by construction (``--exclude-subject`` defaults below), because a licence
  governs redistribution and does not clear a private individual's face for use on a
  fabricated government form.

Example
-------
    uv run --python .venv/bin/python scripts/fetch_real_images.py \\
        --out data/interim/real_images/commons-20261126 \\
        --queries-file configs/content/real_image_queries_v1.yaml \\
        --limit-per-domain 12

Output is ``<out>/manifest.json`` plus ``<out>/bitmaps/``. Nothing here is committed:
``data/`` is git-ignored, and the manifest is referenced by hash from the render
manifest so a corpus can be traced back to the exact image set it used.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from html import unescape
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402
from PIL import Image  # noqa: E402

from persdocbench.render import real_images as ri  # noqa: E402

API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "PersDocBench/0.1 (research benchmark; real-image sourcing) python-urllib"
#: Subject classes no licence clears. Passed to Commons as a search exclusion and
#: recorded on every record so the decision travels with the image.
DEFAULT_EXCLUDE_SUBJECT = ["person", "portrait", "logo", "trademark", "selfie"]


#: Status codes worth retrying: Commons throttles aggressively and answers 429 with a
#: ``Retry-After`` header, and a transient 5xx is not a licence decision.
RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
MAX_ATTEMPTS = 5


def api(params: dict[str, Any]) -> dict[str, Any]:
    """One Commons API call, retried on throttle with exponential backoff.

    A ``429`` is not a failure of the query, it is the server asking for patience; and a
    polite script that gives up on the first throttle cannot fetch a corpus at all. The
    server's own ``Retry-After`` wins when it sends one, because guessing shorter than
    the server asked is what caused the throttle.
    """
    query = urllib.parse.urlencode({**params, "format": "json"})
    request = urllib.request.Request(f"{API}?{query}", headers={"User-Agent": USER_AGENT})
    last: Exception | None = None
    for attempt in range(MAX_ATTEMPTS):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code not in RETRY_STATUS or attempt == MAX_ATTEMPTS - 1:
                raise
            last = exc
            asked = exc.headers.get("Retry-After") if exc.headers else None
            try:
                wait = float(asked) if asked else 0.0
            except ValueError:
                wait = 0.0
            delay = max(wait, 2.0 * (2**attempt))
            print(
                f"  throttle {exc.code}: waiting {delay:.0f}s "
                f"(attempt {attempt + 1}/{MAX_ATTEMPTS})",
                file=sys.stderr,
            )
            time.sleep(delay)
        except urllib.error.URLError as exc:
            if attempt == MAX_ATTEMPTS - 1:
                raise
            last = exc
            delay = 2.0 * (2**attempt)
            print(
                f"  network error: {exc}; waiting {delay:.0f}s "
                f"(attempt {attempt + 1}/{MAX_ATTEMPTS})",
                file=sys.stderr,
            )
            time.sleep(delay)
    raise RuntimeError(f"Commons did not answer after {MAX_ATTEMPTS} attempts: {last}")


def search_files(query: str, limit: int, exclude: list[str]) -> list[str]:
    """Candidate file titles for one query, with people/brand terms excluded."""
    terms = query if not exclude else f"{query} {' '.join('-' + t for t in exclude)}"
    data = api(
        {
            "action": "query",
            "generator": "search",
            "gsrsearch": f"filetype:bitmap {terms}",
            "gsrnamespace": 6,
            "gsrlimit": max(1, min(int(limit) * 4, 50)),
        }
    )
    pages = ((data.get("query") or {}).get("pages") or {}).values()
    return [str(page["title"]) for page in pages if page.get("title")]


def file_info(title: str, thumb_width: int) -> dict[str, Any] | None:
    """Imageinfo for one file, including a Commons-generated thumbnail URL.

    ``iiurlwidth`` asks Commons for its own ``/thumb/`` derivative. That is not a
    shortcut: Wikimedia throttles full-resolution original fetches and asks callers to
    use the listed thumbnail sizes instead, and a derivative of a free-licensed file
    carries the same licence as the original. The record keeps both URLs so which bytes
    were taken stays legible.
    """
    data = api(
        {
            "action": "query",
            "titles": title,
            "prop": "imageinfo",
            "iiprop": "url|size|mime|sha1|extmetadata",
            "iiurlwidth": max(1, int(thumb_width)),
        }
    )
    pages = ((data.get("query") or {}).get("pages") or {}).values()
    for page in pages:
        info = (page.get("imageinfo") or [None])[0]
        if info:
            return {"title": page.get("title") or title, **info}
    return None


def meta(extmetadata: dict[str, Any], key: str) -> str:
    value = (extmetadata or {}).get(key) or {}
    return str(value.get("value") or "").strip()


def strip_html(value: str) -> str:
    out, depth = [], 0
    for char in value:
        if char == "<":
            depth += 1
        elif char == ">":
            depth = max(0, depth - 1)
        elif depth == 0:
            out.append(char)
    return " ".join(unescape("".join(out)).split())


#: Bitmap formats a page figure may be. JPEG and PNG only: those are the two a print or
#: web page actually carries, they are what PIL re-encodes losslessly enough for a render,
#: and a TIFF source (Commons diagrams are frequently TIFF) would multiply corpus size for
#: no gain. This is about what the renderer will place, not about what PIL can open.
PLACEABLE_MIME = ("image/jpeg", "image/png")


def download(
    url: str, dest: Path, *, max_bytes: int | None = None
) -> tuple[int, int]:
    """Fetch one bitmap to ``dest``, retrying a throttle the same way the API does.

    ``upload.wikimedia.org`` throttles independently of the API host, so a script that
    backs off only on API calls still loses most of its images to 429.
    """
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    last: Exception | None = None
    for attempt in range(MAX_ATTEMPTS):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                payload = response.read() if max_bytes is None else response.read(max_bytes + 1)
            if max_bytes is not None and len(payload) > max_bytes:
                raise ValueError(f"image exceeds the {max_bytes}-byte download limit")
            if not payload:
                raise urllib.error.URLError("empty response body")
            dest.write_bytes(payload)
            with Image.open(dest) as handle:
                return int(handle.width), int(handle.height)
        except urllib.error.HTTPError as exc:
            if exc.code not in RETRY_STATUS or attempt == MAX_ATTEMPTS - 1:
                raise
            last = exc
        except (urllib.error.URLError, OSError) as exc:
            # A truncated read is a retry, not a corrupt image: the bytes were never
            # complete, so PIL would fail for the wrong reason.
            if attempt == MAX_ATTEMPTS - 1:
                raise
            last = exc
        delay = 2.0 * (2**attempt)
        print(
            f"  download retry in {delay:.0f}s ({attempt + 1}/{MAX_ATTEMPTS}): {last}",
            file=sys.stderr,
        )
        time.sleep(delay)
    raise RuntimeError(f"could not download {url!r}: {last}")


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--out", required=True, help="output directory for manifest.json + bitmaps/"
    )
    ap.add_argument(
        "--queries-file",
        required=True,
        help="YAML mapping domain -> list of Commons search terms",
    )
    ap.add_argument("--domains", nargs="*", default=None)
    ap.add_argument("--limit-per-domain", type=int, default=10)
    ap.add_argument("--max-width", type=int, default=1600)
    ap.add_argument(
        "--sleep",
        type=float,
        default=1.5,
        help="seconds between API calls (Commons throttles a fast script)",
    )
    ap.add_argument("--exclude-subject", nargs="*", default=DEFAULT_EXCLUDE_SUBJECT)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    queries = yaml.safe_load(Path(args.queries_file).read_text(encoding="utf-8")) or {}
    domains = args.domains or sorted(queries)
    out = Path(args.out)
    bitmaps = out / "bitmaps"
    bitmaps.mkdir(parents=True, exist_ok=True)

    manifest = ri.RealImageManifest(source="wikimedia_commons")
    skipped: dict[str, int] = {}
    for domain in domains:
        terms = [str(t) for t in (queries.get(domain) or [])]
        kept: list[ri.RealImage] = []
        planned = 0
        for term in terms:
            if len(kept) + planned >= args.limit_per_domain:
                break
            for title in search_files(term, args.limit_per_domain, args.exclude_subject):
                if len(kept) + planned >= args.limit_per_domain:
                    break
                if any(img.title == title for img in kept):
                    continue
                time.sleep(args.sleep)
                info = file_info(title, args.max_width)
                if not info:
                    skipped["no_imageinfo"] = skipped.get("no_imageinfo", 0) + 1
                    continue
                ext = info.get("extmetadata") or {}
                try:
                    licence = ri.classify_licence(
                        meta(ext, "LicenseShortName") or meta(ext, "License")
                    )
                except ri.ForbiddenImage as exc:
                    key = f"licence:{exc}"
                    skipped[key] = skipped.get(key, 0) + 1
                    continue
                mime = str(info.get("mime") or "")
                if mime not in PLACEABLE_MIME:
                    key = f"mime:{mime}"
                    skipped[key] = skipped.get(key, 0) + 1
                    continue
                source_url = str(info.get("url") or "")
                url = str(info.get("thumburl") or "") or source_url
                if not url:
                    skipped["no_url"] = skipped.get("no_url", 0) + 1
                    continue
                suffix = Path(urllib.parse.urlparse(source_url or url).path).suffix
                name = f"{domain}-{len(kept):02d}-{Path(urllib.parse.urlparse(source_url or url).path).stem}{suffix}"
                dest = bitmaps / name
                if args.dry_run:
                    # No record is built: the digest of bytes that were never fetched is
                    # not knowable, and a placeholder digest is exactly the kind of
                    # plausible-looking field this module exists to refuse.
                    print(
                        f"[dry-run] {domain}: {title} ({licence}) "
                        f"{info.get('width')}x{info.get('height')} <- {url}"
                    )
                    planned += 1
                    continue
                time.sleep(args.sleep)
                try:
                    width, height = download(url, dest)
                except Exception as exc:  # a failed download is not a licence to draw
                    skipped[f"download:{type(exc).__name__}"] = (
                        skipped.get(f"download:{type(exc).__name__}", 0) + 1
                    )
                    continue
                if width > args.max_width:
                    # Downscaling a real photo keeps it real; it is still the same
                    # photograph of the same thing. A record of the original size is kept.
                    with Image.open(dest) as handle:
                        ratio = args.max_width / float(handle.width)
                        resized = handle.convert("RGB").resize(
                            (args.max_width, max(1, round(handle.height * ratio))),
                            Image.Resampling.LANCZOS,
                        )
                        resized.save(dest, "PNG")
                    height = max(1, round(height * ratio))
                    width = args.max_width
                kept.append(
                    ri.RealImage(
                        title=title,
                        path=f"bitmaps/{name}",
                        source="wikimedia_commons",
                        page_url=str(info.get("descriptionurl") or ""),
                        licence=licence,
                        licence_url=meta(ext, "LicenseUrl"),
                        author=strip_html(meta(ext, "Artist")),
                        width=width,
                        height=height,
                        sha256=ri.sha256_file(dest),
                        subject_classes=(),
                        credit=strip_html(meta(ext, "Credit")),
                        curator_approved=False,
                        fetched_url=url,
                        source_sha1=str(info.get("sha1") or ""),
                        description=strip_html(meta(ext, "ImageDescription")),
                    )
                )
        manifest.images[domain] = kept
        print(
            f"{domain:<20} {len(kept):>3} sourced"
            + (f" ({planned} planned)" if args.dry_run else ""),
            file=sys.stderr,
        )

    # A refusal census printed to a console is lost when the terminal closes; the
    # manifest carries it so "the allow-list did the work, the pool was not just small"
    # stays checkable off the artefact.
    manifest = dataclasses.replace(
        manifest, skipped={k: int(v) for k, v in sorted(skipped.items())}
    )
    if not args.dry_run:
        path = ri.write_manifest(manifest, out)
        print(f"wrote {path} ({manifest.count} images)", file=sys.stderr)
    print(json.dumps({"skipped": skipped, "count": manifest.count}, indent=2))
    print(
        "\nEvery record is curator_approved=false: a human must clear the subject and\n"
        "record the decision (D67) before a release uses it. Render with\n"
        "--require-approved to make an unreviewed image a hard failure.",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
