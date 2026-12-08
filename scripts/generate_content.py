#!/usr/bin/env python3
"""Generate Persian content units: plan -> dispatch -> gate -> store.

Three jobs, deliberately separated:

1. **plan** — decide *which* units to ask for, deterministically, from the register
   profile (domain × subject_field × register shares, largest-remainder allocation).
   The plan is written to disk before any request is sent, so a run is reproducible
   and a reviewer can see what was asked for even if the batch dies.
2. **dispatch** — hand requests to ``Dispatcher``, which owns the per-key token
   buckets, retries and the append-only ledger. Nothing here sleeps on a 429.
3. **store** — accepted text goes to append-only shards; rejects go to
   ``rejects.jsonl`` with their gate report. Nothing is ever edited in place, and no
   rejected sample is deleted: a 30 % reject rate is a finding about the generator.

Model fall-through
------------------
``Disaster`` in a 6,000-request batch is a single model id that stops answering
(measured: 2 of 18 probed models answered in every sweep). The runner therefore runs
rounds over ``provider.model_candidates``: a request that failed with a
*model-shaped* error is re-issued on the next candidate. Content rejections never
fall through — a model that writes lay prose must not be replaced, it must be
recorded.

Usage
-----
    python scripts/generate_content.py --dry-run            # write the plan, no network
    python scripts/generate_content.py --limit 8            # smoke batch
    python scripts/generate_content.py                      # planned batch
    python scripts/generate_content.py --resume             # continue an interrupted run
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import sys
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from persdocbench.content.blocks import decode as decode_blocks  # noqa: E402
from persdocbench.content.blocks import flatten_text  # noqa: E402
from persdocbench.content.dispatcher import Dispatcher, Request, Response  # noqa: E402
from persdocbench.content.dotenv import load_dotenv  # noqa: E402
from persdocbench.content.figures import (  # noqa: E402
    EQUATION_DOMAINS,
    FIGURE_KINDS,
    MULTI_FIGURE_DOMAINS,
    PLACEMENTS,
    REFILL_DOMAINS,
    UNCAPTIONED_DOMAINS,
    allowed_kinds,
    english_text,
    is_billing_measure,
)
from persdocbench.content.gates import (  # noqa: E402
    body_text,
    find_echo,
    mean_words_per_sentence,
    numeric_density,
    prose_lines,
    terminology_density,
    text_sha256,
    word_count,
)
from persdocbench.content.invoices import assemble_invoice, invoice_checks, price_plan  # noqa: E402
from persdocbench.content.keys import KeyPool, parse_keys  # noqa: E402
from persdocbench.content.ledger import Ledger  # noqa: E402
from persdocbench.content.nvidia import (  # noqa: E402
    ModelForbidden,
    ModelUnavailable,
    ModelUnsupported,
    NvidiaClient,
    ParamRejected,
)
from persdocbench.content.questions import (  # noqa: E402
    PERSIAN_LETTER,
    combine_questions,
    typed_questions,
    validated_model_questions,
)
from persdocbench.render.document_graphics import graphics_for_document  # noqa: E402

GEN = ROOT / "configs" / "content" / "generation_v1.yaml"
REG = ROOT / "configs" / "content" / "register_v1.yaml"
PRM = ROOT / "configs" / "content" / "prompts_v1.yaml"
TRAINING = ROOT / "configs" / "content" / "training_corpus_v1.yaml"

# Errors that mean "this model id cannot serve this request", not "the content is bad".
MODEL_ERRORS = (ModelForbidden, ModelUnavailable, ModelUnsupported, ParamRejected)


# --------------------------------------------------------------------------
# plan
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Unit:
    """One content unit to be generated. Deterministic given the run seed."""

    unit_id: str
    domain: str
    subject_field: str
    register: str
    digit_style: str
    angle: str
    image_slot: bool = False  # D37: unit text carries a [FIG: ...] placeholder
    document_variant: str | None = None
    image_topic: str | None = None
    figure_kind: str | None = None
    columns: int = 1
    equation_slot: bool = False
    expand: bool = False

    def meta(self) -> dict[str, object]:
        record: dict[str, object] = {
            "unit_id": self.unit_id,
            "domain": self.domain,
            "subject_field": self.subject_field,
            "register": self.register,
            "digit_style": self.digit_style,
            "angle": self.angle,
            "image_slot": self.image_slot,
            "columns": self.columns,
            "equation_slot": self.equation_slot,
            "expand": self.expand,
        }
        if self.document_variant:
            record["document_variant"] = self.document_variant
        if self.image_topic:
            record["image_topic"] = self.image_topic
        if self.figure_kind:
            record["figure_kind"] = self.figure_kind
        return record


def _largest_remainder(total: int, shares: dict[str, float]) -> dict[str, int]:
    """Allocate ``total`` integer slots by share without drift.

    Rounding each share independently makes a 1,600-unit run miss its own spec; the
    remainder is therefore handed to the largest fractional parts, deterministically
    (ties broken by key name) so the same config always produces the same plan.
    """
    exact = {k: total * v for k, v in shares.items()}
    out = {k: int(v) for k, v in exact.items()}
    left = total - sum(out.values())
    order = sorted(exact, key=lambda k: (-(exact[k] - out[k]), k))
    for k in order[:left]:
        out[k] += 1
    return out


def build_plan(
    *,
    count: int,
    seed: int,
    reg: dict[str, Any],
    prm: dict[str, Any],
    domains: Iterable[str] | None = None,
    subject_fields: Iterable[str] | None = None,
    register: str | None = None,
    image_topics: tuple[str, ...] = (),
    prefix: str = "",
) -> list[Unit]:
    """Allocate ``count`` units across domain × subject_field, then assign registers."""
    rng = random.Random(seed)
    dom_shares = {
        d: float(v.get("share", 1.0 / len(reg["domains"])))
        for d, v in reg["domains"].items()
    }
    if domains:
        keep = set(domains)
        dom_shares = {d: s for d, s in dom_shares.items() if d in keep}
        tot = sum(dom_shares.values())
        dom_shares = {d: s / tot for d, s in dom_shares.items()}
    if not dom_shares:
        raise SystemExit("no domains selected")

    sf_shares = {k: float(v["share"]) for k, v in reg["subject_fields"].items()}
    if subject_fields:
        keep = set(subject_fields)
        sf_shares = {s: w for s, w in sf_shares.items() if s in keep}
        tot = sum(sf_shares.values())
        sf_shares = {s: w / tot for s, w in sf_shares.items()}
    if not sf_shares:
        raise SystemExit("no subject fields selected")

    per_domain = _largest_remainder(count, dom_shares)
    digit_styles = {k: float(v["weight"]) for k, v in prm["digit_styles"].items()}
    angle_ids = [a["id"] for a in prm["angles"]]
    reg_mix_global = {k: float(v["share"]) for k, v in reg["registers"].items()}

    units: list[Unit] = []
    for domain, n in per_domain.items():
        if n == 0:
            continue
        mix = reg["domains"][domain].get("register_mix") or reg_mix_global
        reg_alloc = _largest_remainder(n, mix)
        if register:  # forced register (calibration runs need a single tier)
            reg_alloc = {k: (n if k == register else 0) for k in reg_alloc}
        # A subject field is only eligible in the domains that host it: an
        # engineering vocabulary inside a literary page produced exactly that
        # mismatch on the first live batch (a "book_literary" unit written about
        # pump calibration), which is a planning bug, not a model failure.
        eligible = {
            f: w
            for f, w in sf_shares.items()
            if not reg["subject_fields"][f].get("host_domains")
            or domain in reg["subject_fields"][f]["host_domains"]
        } or sf_shares
        tot = sum(eligible.values())
        eligible = {f: w / tot for f, w in eligible.items()}
        sf_alloc = _largest_remainder(n, eligible)
        filled: list[str] = []
        for reg_name, k in reg_alloc.items():
            filled += [reg_name] * k
        rng.shuffle(filled)
        cells: list[str] = []
        for sf, k in sf_alloc.items():
            cells += [sf] * k
        rng.shuffle(cells)
        variants = tuple(
            (prm.get("domain_spec", {}).get(domain) or {}).get("variants") or {}
        )
        equations = set(random.Random(f"{seed}|{domain}|equation").sample(range(n), round(0.40 * n))) if domain in EQUATION_DOMAINS else set()
        for i in range(n):
            digit_style = rng.choices(
                list(digit_styles), weights=list(digit_styles.values())
            )[0]
            angle = rng.choice(angle_ids)
            image_slot = rng.random() < float(
                reg["domains"][domain].get("image_share", 0.0)
            )
            image_topic = (
                image_topics[i % len(image_topics)]
                if image_topics and domain in {"poster", "website"}
                else None
            )
            columns = {"academic_paper": 2, "news_web": 2 + i % 2,
                       "magazine_article": 2, "book_textbook": 1 + i % 2,
                       "book_literary": 1 + int(i % 3 == 0), "business_report": 2}.get(domain, 1)
            units.append(
                Unit(
                    unit_id=f"{prefix}{domain}_{i:04d}",
                    domain=domain,
                    subject_field=(
                        prm["image_topics"][image_topic]["subject_field"]
                        if image_topic
                        else cells[i]
                    ),
                    register=filled[i],
                    digit_style=digit_style,
                    angle=angle,
                    image_slot=bool(image_topic) or image_slot,
                    document_variant=variants[i % len(variants)] if variants else None,
                    image_topic=image_topic,
                    columns=columns,
                    equation_slot=i in equations,
                )
            )
    units.sort(key=lambda u: u.unit_id)
    return units


def visual_plan(units: list[Unit], *, seed: int, rate: float, kind: str | None) -> list[Unit]:
    planned = {unit.unit_id for unit in units if unit.image_topic}
    eligible = [unit for unit in units if unit.unit_id not in planned
                and any(kind in (None, candidate) for candidate in allowed_kinds(unit.domain))]
    random.Random(seed).shuffle(eligible)
    planned.update(unit.unit_id for unit in eligible[:max(0, round(len(units) * rate) - len(planned))])
    return [replace(unit, image_slot=unit.unit_id in planned,
                    figure_kind=kind if unit.unit_id in planned else None) for unit in units]


def training_profile(reg: dict[str, Any], prm: dict[str, Any]) -> None:
    profile = yaml.safe_load(TRAINING.read_text(encoding="utf-8"))
    domains = reg["domains"]
    for name in tuple(domains):
        if domains[name].get("manual_source"):
            del domains[name]
        else:
            domains[name]["share"] = profile["existing_weight"]
    for name, extension in profile["extensions"].items():
        template = domains[extension["base"]]
        elements = extension["elements"]
        domains[name] = {
            **template, "required_elements": list(elements), "share": extension["weight"],
            "tables_expected": extension.get("tables_expected", 0),
        }
        prm["domain_labels"][name] = {"fa": extension["fa"], "element_labels": elements}
        prm["domain_spec"][name] = {"rules": extension["rules"], "lexicon": "none", "length": extension["length"]}
        for subject in extension["subjects"]:
            reg["subject_fields"][subject].setdefault("host_domains", []).append(name)
    total = sum(domain["share"] for domain in domains.values())
    for domain in domains.values():
        domain["share"] /= total


def partition(units: list[Unit], *, workers: int, index: int) -> list[Unit]:
    """Deterministic slice of the plan for one worker in a multi-process run.

    Hashing the ``unit_id`` instead of slicing ``units[i::n]`` means a worker's
    assignment does not depend on how many other workers were alive when the plan was
    built, so a worker can be restarted alone without reshuffling its neighbours.
    """
    if workers <= 1:
        return units
    return [
        u
        for u in units
        if int(hashlib.sha1(u.unit_id.encode()).hexdigest(), 16) % workers == index
    ]


# --------------------------------------------------------------------------
# prompt
# --------------------------------------------------------------------------
DEFAULT_LENGTH_NOTE = """طول متن: بدنهٔ متن (بدون سرتیتر و بدون ردیف‌های جدول) باید دست‌کم
{target_min} واژه و حداکثر {body_words_max} واژه باشد. نوشته‌های کوتاه‌تر از
{target_min} واژه در بازبینی پذیرفته نمی‌شوند؛ متن کوتاه یعنی جزئیات فنیِ
بخش‌های موجود ناقص است، نه اینکه باید بخش تازه‌ای یا حاشیه‌ای اضافه شود."""


def domain_length_band(
    domain: str, prm: Mapping[str, Any], *, graphic: bool = False,
) -> tuple[float, float]:
    """(min, max) body words for a domain, falling back to the global band."""
    ds = ((prm.get("domain_spec") or {}).get(domain) or {}).get("length") or {}
    length = prm.get("figure_review_length" if graphic else "length") or {}
    lo = float(ds.get("body_words_min", length.get("body_words_min", 0)) or 0)
    hi = float(ds.get("body_words_max", length.get("body_words_max", 0)) or 0)
    return lo, hi


def domain_min_words(domain: str, prm: Mapping[str, Any]) -> int:
    """Hard ``too_short`` floor for a domain.

    The prose default is 40 words. A domain that declares a lower band (D54: a comic
    page of short bubbles) gets its own floor, never one above the prose floor — so a
    long-form domain cannot gain a stricter floor by accident from its band.
    """
    lo, _ = domain_length_band(domain, prm)
    return int(min(40, lo)) if lo else 40


def _variation_line(unit_id: str, variation: Mapping[str, Any]) -> str:
    """One deterministic variation line from a per-domain pool (D54).

    Without it every comic page opened with the same two characters and the same
    first line: the model has no memory of the other pages, so 353 pages collapsed
    onto one template. The pool is indexed by a hash of the unit id, which is stable
    for a given plan and different for every unit.
    """
    if not variation:
        return ""
    seed = int.from_bytes(hashlib.sha256(unit_id.encode()).digest()[:8], "big")
    parts: list[str] = []
    names = [str(n) for n in (variation.get("names") or [])]
    if names:
        start = seed % len(names)
        cast = [names[(start + i) % len(names)] for i in range(min(3, len(names)))]
        parts.append("شخصیت‌های این صفحه (فقط همین نام‌ها): " + "، ".join(cast))
    labelled = (
        ("beats", "وضعیت آغازین"),
        ("settings", "مکان و زمان"),
        ("tones", "حال‌و‌هوا"),
        ("cta", "فراخوان اقدام"),
        ("offers", "پیشنهاد ویژه"),
        ("brands", "نام برند"),
    )
    for i, (key, label) in enumerate(labelled):
        pool = [str(p) for p in (variation.get(key) or [])]
        if pool:
            parts.append(f"{label}: {pool[(seed // (2 ** (i + 1))) % len(pool)]}")
    return "\n".join(parts)


def build_prompt(
    unit: Unit, reg: dict[str, Any], prm: dict[str, Any], *, json_mode: bool = True
) -> tuple[str, str]:
    """Return (system, user) for one unit. No randomness: same unit, same prompt.

    A domain listed in ``prompts_v1.domain_spec`` (D54: manga dialogue, poster display
    copy) replaces the global specialist-prose spec: its own voice, length band, section
    list and output contract. The global spec is written for technical prose and, applied
    to a poster or a comic page, produced a report on a poster layout and clinical
    paragraphs inside speech bubbles.
    """
    domain = reg["domains"][unit.domain]
    dlabel = prm["domain_labels"][unit.domain]
    rphrase = prm["register_phrasing"][unit.register]
    sf_label = prm["subject_field_labels"][unit.subject_field]
    spec = (prm.get("domain_spec") or {}).get(unit.domain) or {}
    ds = {**spec, **(spec.get("variants") or {}).get(unit.document_variant, {})}
    lex = (
        []
        if ds.get("lexicon") == "none"
        else list(reg["subject_fields"][unit.subject_field].get("lexicon_seed", []))
    )
    banned = list(reg["banned_patterns"].get("fa", [])) + list(
        reg["banned_patterns"].get("definition_copulas_fa", [])
    )
    if ds.get("content_kind") == "dialogue":
        # D49 keeps the definition copulas a hard reject for every domain, so the hint
        # must list them here too: hiding a rule the gate still enforces would only make
        # the model fail more often, with no way to know why.
        banned = list(reg["banned_patterns"].get("fa", [])) + list(
            reg["banned_patterns"].get("definition_copulas_fa", [])
        )
    banned += list(ds.get("banned_extra", []))
    element_ids = list(ds.get("elements") or domain["required_elements"])
    if unit.image_slot and "figure" not in element_ids:
        # The element list is the only part of the prompt the contract is really built
        # from ("بخش‌های لازم، به همین ترتیب"). An image page that does not name the
        # image among its parts dropped it 60% of the time even when the contract and a
        # prose instruction both asked for it (D54).
        element_ids.append("figure")
    labels = {
        **dlabel["element_labels"],
        "figure": str(prm.get("figure_element_label", "")),
    }
    if unit.domain == "administrative_letter":
        labels.update(subject="موضوع", date="تاریخ")
    elements = "، ".join(f"{labels.get(e, e)} (role: {e})" for e in element_ids)
    angle = next(a["fa"] for a in prm["angles"] if a["id"] == unit.angle)
    length = ds.get("length") or prm["length"]
    if unit.figure_kind and not ds.get("length"):
        length = prm["figure_review_length"]
    if unit.columns > 1 and not unit.figure_kind:
        length = {"body_words_min": 375, "body_words_max": 600, "target_min": 510 if unit.columns == 3 else 450}
    if unit.expand:
        length = {"body_words_min": 490, "body_words_max": 700, "target_min": 590}
    variation_line = _variation_line(unit.unit_id, ds.get("variation") or {})
    extra_rules = "".join(f"\n{rule}" for rule in ds.get("rules", []))
    if variation_line:
        extra_rules += "\n" + variation_line
    # A dialogue or display-copy page is not explained to a reader: the whole
    # "define the terminology" family of instructions produces exactly the report
    # voice these two domains must not have.
    kind = str(ds.get("content_kind") or "")
    reader_assumes = str(ds.get("audience_fa") or rphrase["reader_assumes_fa"])
    if "defines_terms" in ds:
        defines_terms = str(ds["defines_terms"])
    elif kind in ("dialogue", "display_copy"):
        defines_terms = ""
    else:
        defines_terms = rphrase["defines_terms_line"]
    register_fa = str(ds.get("register_fa") or rphrase["register_fa"])

    system = prm["system"].format(
        domain_fa=dlabel["fa"],
        subject_field_fa=sf_label,
        register_fa=register_fa,
    )
    if ds.get("voice"):
        system = str(ds["voice"]).format(
            domain_fa=dlabel["fa"],
            subject_field_fa=sf_label,
            register_fa=register_fa,
        )
    figure_line = ""
    if unit.figure_kind:
        figure_line = prm["figure_kind_prompts"].get(unit.figure_kind, "")
    elif unit.image_slot and not json_mode:
        # In JSON mode the image must be a block, not a marker buried in a sentence:
        # a "[FIG: ...]" inside body_copy is invisible to the renderer, which needs a
        # (type, caption) block to place a real image (D40/D46). A domain may describe
        # its own image (D54: a comic panel and a poster's main image are not diagrams);
        # the generic prose line is for technical documents only.
        key = "figure_block_instruction" if json_mode else "figure_instruction"
        figure_line = str(ds.get(key) or prm.get(key, ""))
    if unit.image_topic:
        topic = prm["image_topics"][unit.image_topic]["fa"]
        figure_line += (
            f"\nموضوع ثابت عنوان، متن و عکس: {topic}"
            "\nنام خاص مکان یا شیء را در title_en و description_en به انگلیسی بنویسید. "
            "دربارهٔ مکان یا شیء واقعی، سال، ارتفاع، ظرفیت، تعرفه و اندازهٔ تأییدنشده ننویسید."
        )
    table_line = (
        ds.get("table_instruction", prm.get("table_instruction", ""))
        if domain.get("tables_expected", 0)
        else ""
    )
    if unit.domain == "financial_invoice" and unit.document_variant:
        rows = len(price_plan(unit.unit_id, unit.document_variant))
        table_line += f" تعداد ردیف‌ها دقیقاً {rows} باشد."
    json_line = (
        (ds.get("output_contract") or prm.get("json_instruction", ""))
        if json_mode
        else ""
    )
    if json_mode:
        system += (
            "\nخروجی JSON باید کلیدهای title، title_en، subtitle، blocks و questions را "
            "داشته باشد. دادهٔ تصویر و فرمول را تنها در عضو مخصوص آن بگذارید."
        )
        json_line += "\n" + str(prm["document_metadata_contract"])
        json_line += "\n" + str(prm["vqa_contract"])
        json_line += "\n" + str(prm["vqa_evidence_contract"])
        if rule := prm.get("question_rules", {}).get(unit.domain):
            json_line += "\n" + str(rule)
        if unit.image_topic:
            json_line += '\nبرای این موضوع، figure_kind باید "photo" باشد.'
        if unit.image_slot:
            choices = (unit.figure_kind,) if unit.figure_kind else (
                ("photo",) if unit.image_topic else allowed_kinds(unit.domain)
            )
            count = "۱ تا ۳ تصویر" if unit.domain in MULTI_FIGURE_DOMAINS else "دقیقاً یک تصویر"
            caption = "caption_visible=false و caption خالی" if unit.domain in UNCAPTIONED_DOMAINS else "برای زیرنویس تحریریه caption فارسی و caption_visible=true بیاورید، در غیر این صورت false"
            json_line += (
                f"\n{count} با figure_kind فقط از میان {', '.join(choices)} بسازید. "
                "هر figure را در آرایه blocks همان‌جایی بگذارید که باید خوانده شود، کنار متن مربوط به آن. "
                f"برای placement از {', '.join(PLACEMENTS)} و برای aspect از portrait، landscape یا square استفاده کنید. "
                f"برای عکس، description_en موضوع مشخص قابل عکاسی باشد. {caption}. "
                "برای نمودار، header و rows داده‌های فرضی هم‌واحد را کامل بدهید و هرگز مبلغ کل، بدهی یا مبلغ پرداخت را نمودار نکنید. "
                'برای diagram، یک عضو مانند "diagram":{"layout":"branch","nodes":[{"id":"a","label":"ورودی","shape":"ellipse"},{"id":"b","label":"اندازه‌گیری","shape":"box"}],"edges":[{"from":"a","to":"b","label":""}]} در خود figure بگذارید. '
                "layout از vertical، horizontal، branch و cycle انتخاب می‌شود. ساختار باید با موضوع متن مرتبط باشد."
            )
        else:
            json_line += "\nدر این سند هیچ عضو figure قرار ندهید."
        if unit.equation_slot:
            json_line += (
                '\nبین بندهای مربوط، یک عضو {"type":"formula","role":"equation","latex":"E = mc^2"} '
                "با فرمول متفاوت و متناسب با متن قرار دهید و معنی نمادها را در متن فارسی بیان کنید. "
                r"در JSON، هر \ از LaTeX را با \\ بنویسید. از frac، sqrt، sum، int و نمادهای ساده استفاده کنید."
            )
        else:
            json_line += "\nدر این سند عضو formula قرار ندهید."
        if unit.columns > 1:
            json_line += f"\nصفحه {unit.columns} ستون دارد. متن پیوسته را به بندهای کامل ۴۰ تا ۶۰ واژه‌ای تقسیم کنید."
        if unit.expand:
            json_line += "\nبرای پر شدن صفحه جزئیات تازه، مشاهده‌ها و مثال‌های مرتبط اضافه کنید و متن یا عنوان را تکرار نکنید."
    # The template carries two prose-shaped fixed paragraphs; a domain may replace
    # either with its own wording (D54). Both are pre-formatted so the outer format
    # call never sees a stray brace.
    length_note = str(ds.get("length_note") or DEFAULT_LENGTH_NOTE).format(
        target_min=length.get("target_min", length["body_words_min"]),
        body_words_max=length["body_words_max"],
    )
    angle_line = str(ds.get("angle_line") or "زاویهٔ این نمونه: {angle_fa}").format(
        angle_fa=angle
    )
    user = prm["user"].format(
        domain_fa=dlabel["fa"],
        subject_field_fa=sf_label,
        register_fa=register_fa,
        reader_assumes_fa=reader_assumes,
        defines_terms_line=defines_terms,
        elements_fa=elements,
        body_words_min=length["body_words_min"],
        body_words_max=length["body_words_max"],
        target_min=length.get("target_min", length["body_words_min"]),
        numeric_policy_fa=prm["numeric_policy_phrasing"][domain["numeric_policy"]],
        digit_style_fa=prm["digit_styles"][unit.digit_style]["label_fa"],
        angle_fa=angle,
        angle_line=angle_line,
        length_note=length_note,
        figure_line=figure_line,
        table_line=table_line,
        lexicon_hint="، ".join(lex) if lex else "—",
        banned_hint="؛ ".join(banned[:14]),
        output_mode_line=str(
            (prm.get("output_mode_phrasing") or {}).get(
                "json" if json_mode else "text", ""
            )
        ),
        json_instruction=json_line + extra_rules,
    )
    return system, user


def role_labels(
    domain_id: str, reg: dict[str, Any], prm: dict[str, Any]
) -> dict[str, str]:
    """Element labels to strip if the model echoes them: our scaffolding, not content."""
    dlabel = prm["domain_labels"].get(domain_id, {})
    labels: dict[str, str] = {}
    for element in reg["domains"][domain_id]["required_elements"]:
        labels[element] = dlabel.get("element_labels", {}).get(element, element)
    return labels


# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------
@dataclass
class Writer:
    """Append-only writer for accepted units, sharded by count."""

    out_dir: Path
    shard_size: int
    accepted: int = 0
    rejects: int = 0
    completed_units: set[str] = field(default_factory=set, init=False)
    _shard: int = 0
    _in_shard: int = 0

    def __post_init__(self) -> None:
        (self.out_dir / "shards").mkdir(parents=True, exist_ok=True)
        shards = sorted((self.out_dir / "shards").glob("shard-*.jsonl"))
        if shards:
            self._shard = int(shards[-1].stem.removeprefix("shard-"))
            with shards[-1].open("rb") as handle:
                self._in_shard = sum(line.endswith(b"\n") and bool(line.strip()) for line in handle)

    def _path(self) -> Path:
        return self.out_dir / "shards" / f"shard-{self._shard:04d}.jsonl"

    def recover(self, ledger: Ledger) -> None:
        for path in [*sorted((self.out_dir / "shards").glob("shard-*.jsonl")), self.out_dir / "rejects.jsonl"]:
            if not path.is_file():
                continue
            rejected = path.name == "rejects.jsonl"
            with path.open("rb+") as handle:
                while True:
                    position = handle.tell()
                    line = handle.readline()
                    if not line:
                        break
                    if not line.strip():
                        continue
                    try:
                        entry = json.loads(line)
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        if line.endswith(b"\n"):
                            raise
                        handle.seek(position)
                        handle.truncate()
                        break
                    if not line.endswith(b"\n"):
                        handle.write(b"\n")
                        handle.flush()
                        os.fsync(handle.fileno())
                        if path == self._path():
                            self._in_shard += 1
                    rid = entry.get("request_id")
                    if entry.get("unit_id"):
                        self.completed_units.add(str(entry["unit_id"]))
                    if not rid or ledger.is_terminal(rid):
                        continue
                    previous = ledger.get(rid)
                    attempts = previous.attempts if previous else 1
                    if rejected:
                        ledger.mark_rejected(rid, attempts=attempts, reason=str(entry.get("reason") or "recovered"))
                    else:
                        ledger.mark_ok(rid, attempts=attempts, output_sha256=entry["text_sha256"], usage=entry.get("usage"))

    def accept(self, record: dict[str, object]) -> None:
        if self._in_shard >= self.shard_size:
            self._shard += 1
            self._in_shard = 0
        with self._path().open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        self._in_shard += 1
        self.accepted += 1
        self.completed_units.add(str(record["unit_id"]))

    def reject(self, record: dict[str, object]) -> None:
        with (self.out_dir / "rejects.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        self.rejects += 1
        self.completed_units.add(str(record["unit_id"]))


def _config_hashes() -> dict[str, str]:
    out = {}
    for p in (GEN, REG, PRM, TRAINING):
        out[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def file_digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def restore_plan(path: Path, manifest: dict, reg: dict, prm: dict) -> list[Unit]:
    requests = path / "requests.jsonl"
    if manifest.get("schema_version") != 1 or manifest.get("config_sha256") != _config_hashes():
        raise ValueError("prompt or generation configuration differs from the frozen plan")
    if file_digest(Path(__file__)) != manifest.get("generator_sha256"):
        raise ValueError("generator code differs from the frozen plan")
    if file_digest(requests) != manifest.get("requests_sha256"):
        raise ValueError("request plan file digest differs from its manifest")
    units, seen = [], set()
    with requests.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            unit = Unit(**{key: row[key] for key in Unit.__dataclass_fields__ if key in row})
            if unit.unit_id in seen or unit.domain not in reg["domains"] or reg["domains"][unit.domain].get("manual_source"):
                raise ValueError(f"duplicate or unsupported unit {unit.unit_id!r}")
            system, user = build_prompt(unit, reg, prm, json_mode=manifest["format"] == "json")
            if (row.get("system_sha256") != text_sha256(system) or row.get("user_sha256") != text_sha256(user)
                or row.get("model_candidates") != manifest["model_candidates"]):
                raise ValueError(f"prompt or model order changed for {unit.unit_id!r}")
            units.append(unit)
            seen.add(unit.unit_id)
    if len(units) != manifest.get("units"):
        raise ValueError("request count differs from the frozen plan")
    return units


def _read_env() -> None:
    # A launch-injected key must win over a stale .env, so load_dotenv is
    # non-overriding by contract (see dotenv.py).
    env_file = ROOT / ".env"
    if env_file.is_file():
        load_dotenv(env_file)


async def dispatch(
    *,
    units: list[Unit],
    models: list[str],
    gen: dict[str, Any],
    reg: dict[str, Any],
    prm: dict[str, Any],
    out_dir: Path,
    concurrency: int,
    max_attempts: int,
    resume: bool,
    request_timeout: float = 180.0,
    rpm_override: float | None = None,
    json_mode: bool = True,
) -> dict[str, object]:
    pool = KeyPool.from_env(
        gen["provider"]["key_env"],
        rate_per_minute=float(
            rpm_override or gen["provider"]["requests_per_minute_per_key"]
        ),
        burst=int(gen["provider"]["burst_per_key"]),
        stagger_seconds=float(gen["dispatch"].get("stagger_seconds", 0.0)),
    )
    client = NvidiaClient(base_url=gen["provider"]["base_url"], timeout=request_timeout)
    ledger = Ledger(out_dir / "ledger.jsonl")
    writer = Writer(out_dir=out_dir, shard_size=int(gen["dispatch"]["shard_size"]))
    writer.recover(ledger)

    params = {
        "temperature": gen["generation"]["temperature"],
        "top_p": gen["generation"]["top_p"],
        "max_tokens": gen["generation"]["max_tokens"],
    }
    # register_v1 thresholds are the single source; generation_v1 points at them
    banned = list(reg["banned_patterns"]["fa"]) + list(
        reg["banned_patterns"]["definition_copulas_fa"]
    )

    def make(unit: Unit, model: str) -> Request:
        system, user = build_prompt(unit, reg, prm, json_mode=json_mode)
        token_limit = (
            prm.get("domain_spec", {})
            .get(unit.domain, {})
            .get("max_tokens", params["max_tokens"])
        )
        if (unit.columns > 1 and not unit.figure_kind) or unit.expand:
            token_limit = max(int(token_limit), 5500)
        return Request(
            prompt=user,
            model=model,
            params={
                **params,
                "max_tokens": int(token_limit),
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
            variant=unit.unit_id,
            meta={
                **unit.meta(),
                "system_sha256": text_sha256(system),
                "min_words": (
                    prm["figure_review_length"]["body_words_min"]
                    if unit.figure_kind and not prm.get("domain_spec", {}).get(unit.domain, {}).get("length")
                    else domain_min_words(unit.domain, prm)
                ),
            },
        )

    def decode_answer(raw: str, req: Request) -> tuple[str, dict[str, Any] | None]:
        """Raw provider answer -> (text for the gates, structured record).

        Malformed JSON is model-shaped: blocks.decode raises, the dispatcher
        retries, and if it keeps failing the unit falls through to the next
        candidate model. It must never land in rejects.jsonl, which calibrates the
        *content* gates.
        """
        if not json_mode:
            return raw, None
        labels = role_labels(str(req.meta["domain"]), reg, prm)
        payload, text = decode_blocks(raw, labels)
        variant = req.meta.get("document_variant")
        if req.meta["domain"] == "financial_invoice" and variant:
            payload, problem = assemble_invoice(
                payload,
                unit_id=str(req.meta["unit_id"]),
                variant=str(variant),
                digit_style=str(req.meta["digit_style"]),
            )
            if problem:
                payload["invoice_build_error"] = problem
            else:
                text = flatten_text(payload["blocks"])
        payload["provider_output"] = raw
        payload["title_en"] = english_text(payload["title_en"])
        domain = str(req.meta["domain"])
        figure_types = allowed_kinds(domain)
        forced = req.meta.get("figure_kind") or ("photo" if req.meta.get("image_topic") else None)
        if forced:
            figure_types = tuple(kind for kind in figure_types if kind == forced)
        kept = []
        cap = 3 if domain in MULTI_FIGURE_DOMAINS else 1
        good_figures = 0
        for block in payload["blocks"]:
            if block.get("type") == "formula" and (not req.meta.get("equation_slot") or not block.get("latex")):
                continue
            if block.get("type") == "figure":
                if not req.meta.get("image_slot") or block.get("figure_kind") not in figure_types or good_figures >= cap:
                    continue
                block["placement"] = block.get("placement") if block.get("placement") in PLACEMENTS else "inline"
                if domain in UNCAPTIONED_DOMAINS:
                    block["caption_visible"] = False
                if is_billing_measure(str(block.get("caption") or "")):
                    continue
                good_figures += 1
            kept.append(block)
        payload["blocks"] = kept
        payload["has_figure"] = bool(good_figures)
        text = flatten_text(kept)
        uid = str(req.meta["unit_id"])
        derived = typed_questions(uid, payload["facts"], payload["blocks"])
        authored = validated_model_questions(payload["questions"], payload["blocks"], model=req.model)
        payload["llm_questions"] = authored
        payload["questions"] = combine_questions(uid, derived, authored)
        payload["question_evidence_roles"] = {answer["fact_kind"] for answer in derived}
        return text, payload

    def check_payload(payload: dict[str, Any], req: Request) -> list[str]:
        blocks = payload["blocks"]
        variant = req.meta.get("document_variant")
        if not PERSIAN_LETTER.search(payload["title"]):
            return ["missing_persian_title"]
        if not payload["title_en"] or find_echo(payload["title_en"]):
            return ["missing_english_title"]
        if not payload["llm_questions"]:
            return ["missing_grounded_model_vqa"]
        if req.meta["domain"] == "administrative_letter" and (
            {"subject", "date"} - payload["question_evidence_roles"]
        ):
            return ["missing_letter_subject_or_date_question"]
        if req.meta["domain"] == "financial_invoice" and variant:
            if error := payload.get("invoice_build_error"):
                return [str(error)]
            if "amount_due" not in payload["question_evidence_roles"]:
                return ["missing_payable_amount_question"]
            if problems := invoice_checks(blocks, str(variant)):
                return problems
        if req.meta.get("image_slot"):
            graphics = {index for index, _ in graphics_for_document({"domain": req.meta["domain"], "blocks": blocks})}
            valid_images = {
                index for index, b in enumerate(blocks)
                if b.get("type") == "figure" and b.get("figure_kind") == "photo"
                and english_text(b.get("description_en") or b.get("caption_en"))
            }
            assigned = {index for index, block in enumerate(blocks) if block.get("type") == "figure"}
            if not assigned or assigned - graphics - valid_images:
                return ["missing_or_invalid_figure"]
        if req.meta.get("equation_slot") and not any(b.get("type") == "formula" for b in blocks):
            return ["missing_formula"]
        return []

    def on_reject(req: Request, resp: Response, report: Any) -> None:
        """Rejected text is evidence, not noise: calibration of the hard gates
        requires seeing what was rejected. Earlier batches stored only the reason;
        that made it impossible to tell a conversational preamble ("حتما، ...")
        from a legitimate mid-text adverb, so the gate could not be tuned."""
        writer.reject(
            {
                "unit_id": req.meta["unit_id"],
                "request_id": req.id,
                "model": req.model,
                "domain": req.meta["domain"],
                "subject_field": req.meta["subject_field"],
                "register": req.meta["register"],
                "digit_style": req.meta["digit_style"],
                "angle": req.meta["angle"],
                "image_slot": req.meta["image_slot"],
                "document_variant": req.meta.get("document_variant"),
                "image_topic": req.meta.get("image_topic"),
                "figure_kind": req.meta.get("figure_kind"),
                "columns": req.meta["columns"],
                "equation_slot": req.meta["equation_slot"],
                "reason": ",".join(report.reasons),
                "gate": report.as_dict(),
                "text": resp.text,
                "text_sha256": text_sha256(resp.text),
                **(
                    {"provider_output": resp.payload["provider_output"]}
                    if resp.payload and "provider_output" in resp.payload
                    else {}
                ),
                "usage": resp.usage,
                "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "provenance": "synthetic_native",
            }
        )

    def on_ok(req: Request, resp: Response, report: Any) -> None:
        wc = report.words
        payload = resp.payload or {}
        writer.accept(
            {
                "unit_id": req.meta["unit_id"],
                "request_id": req.id,
                "model": req.model,
                "domain": req.meta["domain"],
                "subject_field": req.meta["subject_field"],
                "register": req.meta["register"],
                "digit_style": req.meta["digit_style"],
                "angle": req.meta["angle"],
                "image_slot": req.meta["image_slot"],
                "document_variant": req.meta.get("document_variant"),
                "image_topic": req.meta.get("image_topic"),
                "figure_kind": req.meta.get("figure_kind"),
                "columns": req.meta["columns"],
                "equation_slot": req.meta["equation_slot"],
                "text": resp.text,
                "text_sha256": text_sha256(resp.text),
                **(
                    {
                        "document_id": req.meta["unit_id"],
                        "title": payload["title"],
                        "title_en": payload["title_en"],
                        "questions": payload["questions"],
                        "llm_questions": payload["llm_questions"],
                        "facts": payload["facts"],
                        "provider_output": payload["provider_output"],
                    }
                    if resp.payload
                    else {}
                ),
                **({"invoice_price_source": payload["invoice_price_source"]}
                   if "invoice_price_source" in payload else {}),
                "blocks": (resp.payload or {}).get("blocks", []),
                "has_table": bool((resp.payload or {}).get("has_table")),
                "has_figure": bool((resp.payload or {}).get("has_figure")),
                "label_echo_stripped": (resp.payload or {}).get(
                    "label_echo_stripped", []
                ),
                "markup_fields_stripped": int(
                    (resp.payload or {}).get("markup_fields_stripped") or 0
                ),
                "json_repaired": bool((resp.payload or {}).get("json_repaired")),
                "label_prefix_suspect": (resp.payload or {}).get(
                    "label_prefix_suspect", []
                ),
                "output_format": "json" if resp.payload else "text",
                "words": wc,
                "gate": report.as_dict(),
                "usage": resp.usage,
                "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "provenance": "synthetic_native",
                "generator": "scripts/generate_content.py",
            }
        )

    rounds: list[dict[str, object]] = []
    remaining = {u.unit_id: u for u in units}

    for model in models:
        if not remaining:
            break
        disp = Dispatcher(
            client,
            ledger,
            pool,
            decode=decode_answer,
            check_payload=check_payload,
            concurrency=concurrency,
            max_attempts=max_attempts,
            backoff_base=float(gen["dispatch"]["backoff_base"]),
            backoff_cap=float(gen["dispatch"]["backoff_cap"]),
            banned=banned,
            # per-register thresholds are applied after the fact: one Dispatcher run
            # spans registers, so the strictest value would reject the loosest tier
            on_ok=on_ok,
            on_reject=on_reject,
        )
        def pending_requests(selected: Iterable[Unit], selected_model: str) -> Iterable[Request]:
            for unit in selected:
                request = make(unit, selected_model)
                if resume:
                    ledger.retry_transient(request.id)
                yield request

        stats = await disp.run(pending_requests(remaining.values(), model))
        rounds.append({"model": model, "requests": len(remaining), **stats.summary()})

        # Which units are still eligible for the next model?
        next_remaining: dict[str, Unit] = {}
        for unit in remaining.values():
            r = make(unit, model)
            rec = ledger.get(r.id)
            if rec is None:
                next_remaining[unit.unit_id] = unit
                continue
            if rec.status.value in ("ok", "rejected"):
                continue  # answered, or answered badly: never falls through
            err = rec.error or ""
            if any(
                name in err
                for name in (
                    "ModelForbidden",
                    "ModelUnavailable",
                    "ModelUnsupported",
                    "ParamRejected",
                    "malformed:",
                    "fatal:",
                    "404",
                    "400",
                    "422",
                )
            ):
                next_remaining[unit.unit_id] = unit
            else:
                # transport failure after max_attempts: keep for a later --resume
                pass
        remaining = next_remaining

    return {
        "rounds": rounds,
        "accepted": writer.accepted,
        "rejected": writer.rejects,
        "unfinished": sum(unit.unit_id not in writer.completed_units for unit in units),
        "keys": pool.snapshot(),
        "ledger": ledger.counts(),
        "slept_seconds": round(pool.slept_seconds, 1),
    }


def recompute_metrics(
    record: dict[str, object], reg: dict[str, Any], prm: dict[str, Any]
) -> dict[str, object]:
    """Re-measure one accepted record against its *own* register and lexicon.

    The dispatcher runs one gate for a whole batch, so it cannot know which subject
    field a text belongs to; measuring there leaves terminology density at 0.0 and
    flags every unit. Measured here per record instead, with the lexicon of its
    subject field, and with R5 read off body prose rather than table rows.
    """
    text = str(record.get("text") or "")
    field = str(record.get("subject_field"))
    lex = reg["subject_fields"].get(field, {}).get("lexicon_seed", [])
    body = body_text(text)
    gate = dict(record.get("gate") or {})
    gate["term_density"] = round(terminology_density(text, lex), 4)
    gate["num_density"] = round(numeric_density(text), 4)
    gate["mean_sentence_words"] = round(mean_words_per_sentence(prose_lines(text)), 2)
    gate["words"] = word_count(text)
    gate["words_body"] = word_count(body)
    gate["lexicon_size"] = len(lex)
    gate["lexicon"] = field
    gate["measured_on"] = "body_text (tables/headings excluded from R5)"
    record["gate"] = gate
    record["words"] = gate["words"]
    return record


def apply_register_thresholds(
    records: list[dict[str, object]],
    reg: dict[str, Any],
    prm: dict[str, Any] | None = None,
) -> None:
    """Stamp each accepted record with the *soft* threshold verdict for its register.

    R1/R3/R5 are reported, not enforced: a threshold nobody validated must route a
    sample to human review, never delete it. The Gate-3 pilot calibrates these
    numbers; until then they are advisory and labelled as such.
    """
    r1 = reg["checks"]["R1_terminology_density"]["min"]
    r5 = reg["checks"]["R5_complexity"]
    r3 = reg["checks"]["R3_numeric_density"]["min_by_policy"]
    domain_spec = (prm or {}).get("domain_spec") or {}
    lo = float(prm["length"]["body_words_min"]) if prm else 0.0
    hi = float(prm["length"]["body_words_max"]) if prm else 0.0
    for rec in records:
        gate = dict(rec.get("gate") or {})
        tier = str(rec.get("register"))
        need = float(r1.get(tier, 0))
        # numeric_density is already expressed per 80 words, the same unit the
        # threshold is stated in; the previous comparison multiplied it by 80 again
        # and flagged every sample in the batch.
        domain = str(rec.get("domain"))
        domain_cfg = reg["domains"].get(domain, {})
        ds = domain_spec.get(domain) or {}
        waivers = set(ds.get("waivers") or [])
        graphic = bool(rec.get("figure_kind"))
        band_lo, band_hi = domain_length_band(domain, prm, graphic=graphic) if prm else (lo, hi)
        need_num = float(r3.get(domain_cfg.get("numeric_policy", "moderate"), 0.0))
        flags = []
        if (
            "R1_terminology_density" not in waivers
            and gate.get("term_density", 0.0) < need
        ):
            flags.append("R1_below_min")
        if "R5_complexity" not in waivers and not (
            r5["min"] <= gate.get("mean_sentence_words", 0) <= r5["max"]
        ):
            flags.append("R5_out_of_band")
        if band_lo and not (band_lo * 0.9 <= gate.get("words_body", 0) <= band_hi * 1.1):
            flags.append("length_out_of_band")
        if (
            "R3_numeric_density" not in waivers
            and need_num
            and gate.get("num_density", 0.0) < need_num
        ):
            flags.append("R3_below_min")
        gate["soft_flags"] = flags
        gate["thresholds_source"] = "configs/content/register_v1.yaml (uncalibrated)"
        if waivers:
            gate["waived_checks"] = sorted(waivers)
        if ds.get("length") or graphic:
            gate["length_band"] = [band_lo, band_hi]
        rec["gate"] = gate


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--count",
        type=int,
        default=None,
        help="units to plan (default: units.content_units_core from the spec)",
    )
    ap.add_argument(
        "--limit", type=int, default=None, help="hard cap on dispatched units"
    )
    ap.add_argument("--domain", action="append", help="restrict to a domain (repeatable)")
    ap.add_argument(
        "--only-domain",
        action="append",
        help=(
            "dispatch only these domains of the *full* plan; the plan itself is "
            "unchanged, so unit ids stay identical to a full run (used to "
            "regenerate one domain's content without renumbering the corpus)"
        ),
    )
    ap.add_argument(
        "--only-unit",
        action="append",
        help=(
            "dispatch only these unit ids (repeatable). Used to repair specific units "
            "after an audit — a missing figure, a rejected unit — without a full pass"
        ),
    )
    ap.add_argument(
        "--subject-field", action="append", help="restrict to a subject field"
    )
    ap.add_argument("--register", default=None, help="force one register tier")
    ap.add_argument(
        "--image-topic",
        action="append",
        default=[],
        help="repeatable topic ID from prompts_v1.yaml for a poster or website with a sourced photo",
    )
    ap.add_argument(
        "--figure-rate",
        type=float,
        help="share of selected documents to request a figure for; fixed photo topics take priority",
    )
    ap.add_argument(
        "--figure-kind", choices=FIGURE_KINDS,
        help="request this type of labeled graphic on the selected figure pages",
    )
    ap.add_argument("--profile", choices=("benchmark", "training"), default="benchmark")
    ap.add_argument("--expand-from", type=Path, help="regenerate prose units listed in a render's needs-more-text.jsonl")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--model", default=None, help="override the candidate list")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-attempts", type=int, default=4)
    ap.add_argument("--out", default=None, help="run directory (default: stamped)")
    ap.add_argument(
        "--resume", action="store_true", help="skip requests already terminal"
    )
    ap.add_argument(
        "--request-timeout",
        type=float,
        default=180.0,
        help="per-request read timeout in seconds (default 180)",
    )
    ap.add_argument(
        "--rpm",
        type=float,
        default=None,
        help="override requests/minute/key (the service uses this)",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=1,
        help="total workers in this run; with --worker-index, plan a slice",
    )
    ap.add_argument(
        "--worker-index", type=int, default=0, help="0-based index of this worker"
    )
    ap.add_argument(
        "--format",
        choices=("json", "text"),
        default="json",
        help="provider output format (default json: D46). text = legacy free prose",
    )
    ap.add_argument("--dry-run", action="store_true", help="write the plan, send nothing")
    ap.add_argument("--from-plan", type=Path, help="replay an offline request plan directory")
    args = ap.parse_args(argv)

    frozen = None
    if args.from_plan:
        if any((args.count, args.limit, args.domain, args.only_domain, args.only_unit, args.subject_field,
                args.register, args.image_topic, args.figure_rate is not None, args.figure_kind, args.expand_from, args.model)):
            ap.error("--from-plan already fixes the units, prompts and model candidates")
        try:
            frozen = json.loads((args.from_plan / "request-plan.json").read_text(encoding="utf-8"))
            args.profile, args.format, args.seed = (frozen[key] for key in ("profile", "format", "seed"))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            ap.error(f"cannot read frozen request plan: {exc}")
    gen = yaml.safe_load(GEN.read_text(encoding="utf-8"))
    reg = yaml.safe_load(REG.read_text(encoding="utf-8"))
    prm = yaml.safe_load(PRM.read_text(encoding="utf-8"))
    if args.profile == "training":
        training_profile(reg, prm)
    if args.image_topic:
        selected_domains = set(args.only_domain or args.domain or ())
        if not selected_domains & {"poster", "website"}:
            ap.error("--image-topic requires a poster or website selection")
        unknown = set(args.image_topic) - set(prm.get("image_topics", {}))
        if unknown:
            ap.error(f"unknown image topic(s): {sorted(unknown)}")
    if args.image_topic and args.figure_kind:
        ap.error("--image-topic selects photos and cannot be combined with --figure-kind")

    count = args.count
    if count is None:
        if args.profile == "training":
            count = int(yaml.safe_load(TRAINING.read_text(encoding="utf-8"))["target_pages"])
        else:
            bench = yaml.safe_load((ROOT / "configs" / "benchmark" / "benchmark_v1.yaml").read_text(encoding="utf-8"))
            count = int(bench["units"]["content_units_core"])
    if args.limit:
        count = min(count, args.limit)

    units = build_plan(
        count=count,
        seed=args.seed,
        reg=reg,
        prm=prm,
        domains=args.domain,
        subject_fields=args.subject_field,
        register=args.register,
        image_topics=tuple(args.image_topic),
        prefix="train_" if args.profile == "training" else "",
    ) if frozen is None else []
    if frozen is not None:
        try:
            units = restore_plan(args.from_plan, frozen, reg, prm)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            ap.error(f"cannot replay request plan: {exc}")
    units = [u for u in units if not reg["domains"][u.domain].get("manual_source")]
    figure_rate = args.figure_rate if args.figure_rate is not None else (1.0 if args.figure_kind else 0.65)
    if not 0 <= figure_rate <= 1:
        ap.error("--figure-rate must be between 0 and 1")
    if args.format == "json" and frozen is None:
        units = visual_plan(units, seed=args.seed, rate=figure_rate, kind=args.figure_kind)
    if args.only_domain:
        # Dispatch filter, applied *after* the plan is built: --domain changes the plan
        # (and therefore the unit ids), --only-domain does not. This is how one domain's
        # content is regenerated without renumbering the whole corpus.
        keep = set(args.only_domain)
        units = [u for u in units if u.domain in keep]
        if not units:
            raise SystemExit(f"--only-domain selected nothing: {sorted(keep)}")
    if args.only_unit:
        want = set(args.only_unit)
        units = [u for u in units if u.unit_id in want]
        got = {u.unit_id for u in units}
        if got != want:
            raise SystemExit(f"unknown unit id(s): {sorted(want - got)}")
    if args.expand_from:
        with args.expand_from.open(encoding="utf-8") as handle:
            queue = [json.loads(line) for line in handle if line.strip()]
        wanted = {row["unit_id"] for row in queue if row.get("domain") in REFILL_DOMAINS}
        available = {unit.unit_id for unit in units}
        if missing := (wanted - available):
            ap.error(f"refill queue does not match the original unit plan ({len(missing)} missing IDs)")
        units = [replace(unit, expand=True) for unit in units if unit.unit_id in wanted]
    if args.workers > 1:
        if not 0 <= args.worker_index < args.workers:
            ap.error("--worker-index must be in [0, --workers)")
        units = partition(units, workers=args.workers, index=args.worker_index)
    if not units:
        ap.error(
            "no synthetic units selected; comic pages are reserved for manual sourcing"
        )
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_dir = (
        Path(args.out).resolve()
        if args.out
        else ROOT / "data" / "interim" / "gen" / stamp
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.from_plan and args.from_plan.resolve() == out_dir:
        ap.error("select a separate --out directory for results")

    models = list(frozen["model_candidates"]) if frozen is not None else (
        [args.model] if args.model else list(gen["provider"]["model_candidates"])
    )
    never = set(gen["provider"].get("never_use") or [])
    clash = [m for m in models if m in never]
    if clash:
        raise SystemExit(f"model(s) in provider.never_use: {clash}")

    # plan first, always: a run that dies must still say what it asked for
    requests = out_dir / "requests.jsonl"
    pending_requests = requests.with_suffix(".tmp")
    with pending_requests.open("w", encoding="utf-8") as fh:
        for unit in units:
            system, user = build_prompt(unit, reg, prm, json_mode=args.format == "json")
            row = {
                **unit.meta(),
                "model_candidates": models,
                "system_sha256": text_sha256(system),
                "user_sha256": text_sha256(user),
                "prompt_chars": len(system) + len(user),
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    plan_path = out_dir / "request-plan.json"
    request_plan = {
        "schema_version": 1, "profile": args.profile, "format": args.format, "seed": args.seed,
        "config_sha256": _config_hashes(), "requests_sha256": file_digest(pending_requests),
        "model_candidates": models, "units": len(units), "generator_sha256": file_digest(Path(__file__)),
    }
    if ((args.resume or (out_dir / "ledger.jsonl").is_file()) and plan_path.is_file()
        and json.loads(plan_path.read_text(encoding="utf-8")) != request_plan):
        pending_requests.unlink()
        ap.error("the existing results directory has a different worker plan")
    pending_requests.replace(requests)
    pending_plan = plan_path.with_suffix(".tmp")
    pending_plan.write_text(json.dumps(request_plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending_plan.replace(plan_path)

    by_domain = Counter(u.domain for u in units)
    by_register = Counter(u.register for u in units)
    by_field = Counter(u.subject_field for u in units)
    by_digits = Counter(u.digit_style for u in units)
    by_image = Counter(bool(u.image_slot) for u in units)
    by_table = Counter(
        bool(reg["domains"][u.domain].get("tables_expected", 0)) for u in units
    )
    print(f"run dir     : {out_dir}")
    print(f"units       : {len(units)}  (seed {args.seed})")
    print(f"models      : {', '.join(models)}")
    print(f"domains     : {dict(sorted(by_domain.items()))}")
    print(f"registers   : {dict(sorted(by_register.items()))}")
    print(f"fields      : {dict(sorted(by_field.items()))}")
    print(f"digit style : {dict(sorted(by_digits.items()))}")
    print(f"image slots : {dict(sorted(by_image.items()))}  (D37)")
    print(f"formula slots: {sum(unit.equation_slot for unit in units)}")
    print(f"tbl expected: {dict(sorted(by_table.items()))}  (tables_expected)")

    if args.dry_run:
        sysmsg, usermsg = build_prompt(
            units[0], reg, prm, json_mode=args.format == "json"
        )
        print("\n--- sample prompt (system) ---")
        print(sysmsg.strip())
        print("\n--- sample prompt (user) ---")
        print(usermsg.strip())
        print(f"\nplan written: {out_dir / 'requests.jsonl'} ({len(units)} rows)")
        return 0

    _read_env()
    if base_url := os.environ.get("NVIDIA_BASE_URL"):
        gen["provider"]["base_url"] = base_url
    raw = os.environ.get(gen["provider"]["key_env"])
    pool_keys = parse_keys(raw)
    if not pool_keys:
        raise SystemExit(
            f"{gen['provider']['key_env']} is empty: export it or use --dry-run"
        )
    print(
        f"keys        : {len(pool_keys)} "
        f"(fixed capacity {len(pool_keys) * gen['provider']['requests_per_minute_per_key']:.0f} req/min)"
    )

    result = asyncio.run(
        dispatch(
            units=units,
            models=models,
            gen=gen,
            reg=reg,
            prm=prm,
            out_dir=out_dir,
            concurrency=args.concurrency,
            max_attempts=args.max_attempts,
            resume=args.resume,
            request_timeout=args.request_timeout,
            rpm_override=args.rpm,
            json_mode=args.format == "json",
        )
    )

    # re-read accepted records from the shards to apply per-register soft thresholds
    accepted: list[dict[str, object]] = []
    for shard in sorted((out_dir / "shards").glob("shard-*.jsonl")):
        with shard.open(encoding="utf-8") as source:
            accepted.extend(json.loads(line) for line in source if line.strip())
    accepted[:] = [recompute_metrics(r, reg, prm) for r in accepted]
    apply_register_thresholds(accepted, reg, prm)

    words = [int(r["words"]) for r in accepted]
    flag_counts = Counter(
        f for r in accepted for f in (r.get("gate") or {}).get("soft_flags", [])
    )
    manifest = {
        "run_id": out_dir.name,
        "profile": args.profile,
        "training_profile_sha256": text_sha256(TRAINING.read_text(encoding="utf-8")) if args.profile == "training" else None,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "config_sha256": _config_hashes(),
        "seed": args.seed,
        "output_format": args.format,
        "units_planned": len(units),
        "workers": args.workers,
        "worker_index": args.worker_index,
        "model_candidates": models,
        "max_tokens_by_domain": {
            name: int(
                prm.get("domain_spec", {})
                .get(name, {})
                .get("max_tokens", gen["generation"]["max_tokens"])
            )
            for name in sorted(by_domain)
        },
        "provider_base_url": gen["provider"]["base_url"],
        "generation_params": gen["generation"],
        "keys_used": [k["id"] for k in result["keys"]["keys"]],  # fingerprints only
        "accepted": len(accepted),
        "draft_vqa_questions": sum(len(r.get("questions") or []) for r in accepted),
        "rejected": int(result["rejected"]),
        "unfinished": int(result["unfinished"]),
        "words_total": sum(words),
        "words_median": sorted(words)[len(words) // 2] if words else 0,
        "soft_flags": dict(flag_counts),
        "rounds": result["rounds"],
        "ledger_counts": result["ledger"],
        "artefacts": {
            "plan": "requests.jsonl",
            "ledger": "ledger.jsonl",
            "accepted": "shards/shard-*.jsonl",
            "rejects": "rejects.jsonl",
        },
        "provenance": "synthetic_native",
        "note": "Rejects are retained deliberately. A high reject rate is a finding about "
        "the generator, not a batch to be silently retried away.",
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    if accepted:
        flags_path = out_dir / "shards" / "accepted-with-flags.jsonl"
        pending_flags = flags_path.with_suffix(".tmp")
        with pending_flags.open("w", encoding="utf-8") as fh:
            for rec in accepted:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        pending_flags.replace(flags_path)

    print(f"\naccepted    : {len(accepted)}")
    print(f"rejected    : {result['rejected']}")
    print(f"unfinished  : {result['unfinished']}")
    print(f"words       : total {sum(words)}, median {manifest['words_median']}")
    print(f"soft flags  : {dict(flag_counts) or '{}'}")
    print(f"ledger      : {result['ledger']}")
    print(f"manifest    : {out_dir / 'manifest.json'}")
    for rnd in result["rounds"]:
        print(
            f"  round {rnd['model']}: sent {rnd['sent']} ok {rnd['ok']} "
            f"rejected {rnd['rejected']} failed {rnd['failed']} retries {rnd['retries']}"
        )
    return 1 if result["unfinished"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
