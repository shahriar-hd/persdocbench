#!/usr/bin/env python
"""Validate the Gate-4 rendering matrix against the code that implements it.

``configs/content/rendering_v1.yaml`` is an approval document: the user signs off
page sizes, proportions, templates, colours, degradation profiles with their
probabilities and severity ranges. A signature that drifts from the renderer is
worse than no signature, so this script refuses the matrix unless

* every effect named in every profile exists in ``render.augment.EFFECTS``, and
  no effect from ``unapproved_effects`` is used by any profile;
* the construction tokens promised by ``benchmark_v1.yaml`` for P1a/P1b are
  exactly the effects the two profiles apply -- a benchmark condition that cannot
  be produced from this matrix is a defect;
* the template map, the figure-kind map and the capture map are identical in the
  config and in the package;
* the fit ladder stays inside the declared font-size and margin envelope;
* the fixed envelope is coherent (page shares sum to 1, DPI above the readability
  floor, the font inventory present with enough families and weights).

Exit code is 0 when the matrix is internally consistent, 1 otherwise; status
``proposed`` vs ``approved`` is reported, not enforced -- approval is a human act.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402

from persdocbench.render import assets as ast  # noqa: E402
from persdocbench.render import augment as aug  # noqa: E402
from persdocbench.render import figures as figs  # noqa: E402
from persdocbench.render import fit  # noqa: E402
from persdocbench.render import fonts as fnt  # noqa: E402
from persdocbench.render import real_images as real_imgs  # noqa: E402
from persdocbench.render import recipe as rc  # noqa: E402
from persdocbench.render import style as sty  # noqa: E402
from persdocbench.render import templates as tpl  # noqa: E402

CONFIG = ROOT / "configs/content/rendering_v1.yaml"
BENCHMARK = ROOT / "configs/benchmark/benchmark_v1.yaml"
REGISTER = ROOT / "configs/content/register_v1.yaml"

RESET, RED, GREEN, YELLOW = "\033[0m", "\033[31m", "\033[32m", "\033[33m"


class Report:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.notes: list[str] = []

    def check(self, ok: bool, message: str) -> None:
        tag = f"{GREEN}ok{RESET}  " if ok else f"{RED}FAIL{RESET}"
        print(f"  {tag} {message}")
        if not ok:
            self.errors.append(message)

    def note(self, message: str) -> None:
        print(f"  {YELLOW}note{RESET} {message}")
        self.notes.append(message)


def _band(spec: object) -> tuple[float, float]:
    if isinstance(spec, dict):
        return float(spec.get("min", 0.0)), float(spec.get("max", 0.0))
    lo, hi = spec  # type: ignore[misc]
    return float(lo), float(hi)


def _benchmark_tokens(config: dict) -> dict[str, set[str]]:
    tokens: dict[str, set[str]] = {}
    for key, spec in (config.get("conditions") or {}).items():
        if isinstance(spec, dict) and isinstance(spec.get("construction"), list):
            tokens[str(key)] = {str(t) for t in spec["construction"]}
    return tokens


def main() -> int:
    rep = Report()
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    bench = yaml.safe_load(BENCHMARK.read_text(encoding="utf-8"))
    register = yaml.safe_load(REGISTER.read_text(encoding="utf-8"))
    fixed = cfg.get("fixed") or {}
    proposed = cfg.get("proposed") or {}
    profiles = proposed.get("profiles") or {}
    amendments = cfg.get("amendments") or []

    print(f"\n{CONFIG.relative_to(ROOT)}")
    status = str(cfg.get("status"))
    print(f"  status: {status!r}   approved: {cfg.get('approved')!r}")
    rep.check(status in {"proposed", "approved"}, f"status is a known value ({status!r})")
    if status != "approved":
        rep.note(
            "not 'approved': a corpus render is refused unless --allow-proposed is passed"
        )
    refs = [str(r) for r in (cfg.get("decision_refs") or [])]
    rep.check(
        len(refs) >= 5 and all(r.startswith("D") for r in refs),
        f"decision refs recorded ({len(refs)}: {', '.join(refs)})",
    )

    # ---- fixed envelope -------------------------------------------------- #
    print("\nfixed envelope")
    shares = {str(k): float(v) for k, v in (fixed.get("page_sizes") or {}).items()}
    rep.check(
        abs(sum(shares.values()) - 1.0) < 1e-9,
        f"page shares sum to 1 ({sum(shares.values()):.4f})",
    )
    rep.check(
        {"A4_portrait", "A4_landscape"} <= set(shares),
        "A4 portrait and landscape are both present",
    )
    dpi = int(fixed.get("dpi_render", 0))
    rep.check(dpi >= 150, f"dpi_render >= 150 ({dpi})")
    rep.check(
        str(fixed.get("colorspace")) == "rgb",
        f"render colourspace is rgb ({fixed.get('colorspace')})",
    )
    fmin, fmax = _band(fixed.get("font_pt"))
    rep.check(8.0 <= fmin < fmax <= 14.0, f"font_pt band is sane ({fmin}-{fmax} pt)")
    mmin, mmax = _band(fixed.get("margins_cm"))
    rep.check(0.5 <= mmin <= mmax <= 3.0, f"margins_cm band is sane ({mmin}-{mmax} cm)")
    # The ladder carries a third value now (the figure scale), and it is *code*: the ladder
    # the renderer walks is persdocbench.render.fit.FIT_LADDER. Comparing the two is the
    # point -- A2 existed because a value the script used and a value the config declared
    # were never checked against each other.
    declared = [tuple(float(v) for v in r) for r in (fixed.get("fit_ladder") or [])]
    ladder = [(r[0], r[1]) for r in declared]
    rep.check(
        declared == [tuple(r) for r in fit.FIT_LADDER],
        "declared fit ladder equals persdocbench.render.fit.FIT_LADDER",
    )
    rep.check(2 <= len(ladder) <= 8, f"fit ladder is bounded ({len(ladder)} rungs)")
    rep.check(
        all(fmin <= pt <= fmax and mmin <= m <= mmax for pt, m in ladder),
        "every fit rung is inside the declared font-size and margin envelope",
    )
    rep.check(
        all(ladder[i][0] > ladder[i + 1][0] for i in range(len(ladder) - 1))
        if ladder
        else True,
        "fit ladder shrinks the font monotonically",
    )
    scales = [r[2] for r in declared]
    rep.check(
        all(fit.MIN_FIGURE_SCALE <= s <= 1.2 for s in scales) if scales else True,
        f"every fit rung keeps the figure above {fit.MIN_FIGURE_SCALE} and at most 1.2x",
    )
    rep.check(
        all(scales[i] >= scales[i + 1] for i in range(len(scales) - 1))
        if scales
        else True,
        "fit ladder never enlarges the figure as the page tightens",
    )
    rep.check(
        set(shares) <= set(fit.PAGE_PROMOTION),
        "every declared page size has a promotion target",
    )
    rep.check(
        fit.PAGE_PROMOTION.get("A4_portrait") == "A3_portrait"
        and fit.PAGE_PROMOTION.get("A3_portrait") == "A3_portrait",
        "promotion stops at A3 and never leaves the matrix",
    )
    rep.check(
        fixed.get("one_page_per_document") is True, "one_page_per_document is true (D45)"
    )
    rep.check(
        bool(fixed.get("fonts_inventory"))
        and (ROOT / str(fixed["fonts_inventory"])).exists(),
        f"font inventory exists ({fixed.get('fonts_inventory')})",
    )
    fonts = yaml.safe_load(
        (ROOT / str(fixed["fonts_inventory"])).read_text(encoding="utf-8")
    )
    roles = fonts.get("families") or {}
    named = [e for entries in roles.values() for e in entries if isinstance(e, dict)]
    total = int((fonts.get("counts") or {}).get("total") or len(named))
    rep.check(
        total >= int(fixed.get("families_min", 0)),
        f"font families >= families_min ({total} >= {fixed.get('families_min')})",
    )
    verified = int((fonts.get("counts") or {}).get("licence_verified") or 0)
    pending = int((fonts.get("counts") or {}).get("excluded_or_pending") or 0)
    rep.check(
        verified + pending >= total,
        f"every family is licence-verified or explicitly excluded "
        f"({verified} verified + {pending} excluded >= {total})",
    )
    rep.check(
        len(roles.get("handwriting_like") or [])
        >= int(fonts.get("policy", {}).get("handwriting_like_min_families", 0)),
        f"handwriting-like families meet the minimum ({len(roles.get('handwriting_like') or [])})",
    )
    rep.check(
        int(fixed.get("weights_per_family_min", 0)) >= 1,
        f"weights_per_family_min is set ({fixed.get('weights_per_family_min')})",
    )
    rep.check(
        float(fonts.get("policy", {}).get("nastaliq_page_share_cap", 1.0))
        == float(fixed.get("nastaliq_page_share_cap", 0.0)),
        "the nastaliq cap agrees with fonts_v1 policy",
    )
    rep.check(
        set(proposed.get("typography_roles") or {})
        <= set(roles)
        | {"body", "heading", "display", "literary", "code", "handwriting_slot"},
        f"every typography role names a font pool ({sorted(proposed.get('typography_roles') or {})})",
    )
    rep.check(
        {str(v) for v in (proposed.get("typography_roles") or {}).values()} <= set(roles),
        "every typography role maps to an existing family pool",
    )
    rep.check(
        0.0 < float(fixed.get("nastaliq_page_share_cap", 1.0)) <= 0.2,
        f"nastaliq page share cap is bounded ({fixed.get('nastaliq_page_share_cap')})",
    )
    rep.check(
        "handwriting_like" not in fnt.DIGITAL_ROLES,
        "handwriting is a capture mode, not a digital font (see render.fonts)",
    )
    rep.check(
        "handwriting_slot" in set(proposed.get("typography_roles") or {}),
        "the inventory's handwriting pool is recorded for review material only",
    )
    rep.check(
        sorted(fnt.DISPLAY_DOMAINS) == sorted(proposed.get("display_domains") or []),
        f"display domains match the code ({sorted(fnt.DISPLAY_DOMAINS)})",
    )
    rep.check(
        str(proposed.get("literary_domain") or "") == fnt.LITERARY_DOMAIN,
        f"literary domain matches the code ({fnt.LITERARY_DOMAIN})",
    )
    rep.check(
        abs(fnt.DISPLAY_SHARE - float(proposed.get("display_share", -1))) < 1e-9,
        f"display share matches the code ({fnt.DISPLAY_SHARE})",
    )
    rep.check(
        set(fnt.DIGITAL_ROLES) <= set(roles) | {"monospace"},
        f"every digital role exists in the inventory ({sorted(fnt.DIGITAL_ROLES)})",
    )
    rep.check(
        fixed.get("redistribute_font_files") is False,
        "font files are never redistributed",
    )
    conditions = [str(c) for c in (fixed.get("conditions") or [])]
    rep.check(
        conditions == ["P0", "P1a", "P1b"],
        f"digital conditions are P0/P1a/P1b ({conditions})",
    )
    rep.check(
        fixed.get("capture_map") == rc.DEFAULT_CAPTURE_MAP, "capture_map matches the code"
    )
    rep.check(
        set(conditions) <= set(fixed.get("capture_map") or {}),
        "every condition has a capture method",
    )

    # ---- templates, colours, formats, figures ---------------------------- #
    print("\ntemplates, colours, formats, figures")
    rep.check(
        proposed.get("templates") == tpl.DOMAIN_TEMPLATE,
        "template map matches the renderer",
    )
    domains = set(register.get("domains") or {})
    rep.check(
        domains == set(proposed.get("templates") or {}),
        f"all {len(domains)} register domains have a template",
    )
    rep.check(
        {str(t) for t in (proposed.get("templates") or {}).values()}
        <= set(tpl.TEMPLATES),
        "every mapped template exists in the renderer",
    )
    colours = proposed.get("colours") or {}
    rep.check(
        abs(
            float(colours.get("rgb_share", 0))
            + float(colours.get("grayscale_share", 0))
            - 1.0
        )
        < 1e-9,
        "colour shares sum to 1",
    )
    rep.check(
        0.0 < float(colours.get("grayscale_share", 0)) < 1.0,
        f"greyscale share is a real minority mode ({colours.get('grayscale_share')})",
    )
    formats = proposed.get("output_formats") or {}
    rep.check(
        set(formats) == {"image", "document", "source", "recipe"},
        f"output formats are image/document/source/recipe ({sorted(formats)})",
    )
    rep.check(formats.get("image") == "png", "image of record is lossless png")
    rep.check(
        str(formats.get("document")) == "pdf",
        "a pdf layout artefact is produced (its text layer is not ground truth, D53)",
    )
    props = proposed.get("proportions") or {}
    fa_min, fa_max = _band(props.get("figure_area_share") or {})
    rep.check(
        0.0 < fa_min < fa_max < 1.0, f"figure area share is plausible ({fa_min}-{fa_max})"
    )
    widths = props.get("figure_width_pct") or {}
    rep.check(
        tuple(widths.get("single_column") or ()) == tpl.SINGLE_COLUMN_FIGURE_PCT
        and tuple(widths.get("multi_column") or ()) == tpl.MULTI_COLUMN_FIGURE_PCT,
        "column-relative figure widths match the renderer",
    )
    document_formats = proposed.get("document_formats") or {}
    for name, document in document_formats.items():
        sizes = document.get("size_choices_px") or []
        rep.check(
            name in tpl.TEMPLATES
            and bool(sizes)
            and all(
                len(size) == 2 and all(isinstance(x, int) and x > 0 for x in size)
                for size in sizes
            )
            and 0 < document.get("margin_scale", 0) <= 1,
            f"{name}: valid custom canvases and margin scale",
        )
    tr_min, tr_max = _band(props.get("table_row_range") or {})
    rep.check(
        2 <= tr_min < tr_max <= 40, f"table row range is plausible ({tr_min}-{tr_max})"
    )
    rep.check(
        proposed.get("figures", {}).get("kind_by_domain") == figs.DOMAIN_FIGURE_KIND,
        "figure-kind map matches the renderer",
    )
    rep.check(
        proposed.get("figures", {}).get("text_inside_images")
        == "shaped_persian_and_numbers",
        "figures use shaped Persian labels and numeric values",
    )
    rep.check(
        proposed.get("figures", {}).get("source") == "generated_illustration",
        "figure source is declared a generated illustration",
    )
    rep.check(
        set(proposed.get("figures", {}).get("real_sourcing", {}))
        >= {"source", "licence_recorded_per_image"},
        "real-image sourcing records a licence per image (D40)",
    )

    print("\nmanual sourcing and real photographs")
    figures_kind = dict(proposed.get("figures", {}).get("kind_by_domain") or {})
    manual = {
        name for name, spec in register["domains"].items() if spec.get("manual_source")
    }
    rep.check(
        manual == {"manga"} and proposed["templates"].get("manga") == "text_sample",
        "comic pages are manual-source; the old template name resolves historical recipes",
    )
    rep.check(
        {d for d, kind in figures_kind.items() if kind == figs.NONE_KIND}
        == figs.NO_FIGURE_DOMAIN
        and all(not figs.DOMAIN_FIGURE_POOL[d] for d in figs.NO_FIGURE_DOMAIN),
        "poster and website slots require a sourced image and comic artwork is manual",
    )
    real = proposed.get("real_images") or {}
    rep.check(
        str(real.get("source")) == "wikimedia_commons",
        "real images come from a source whose licences can be read (wikimedia_commons)",
    )
    rep.check(
        bool(real.get("licence_recorded_per_image")),
        "a licence is recorded for each real image, not for the collection",
    )
    rep.check(
        set(real.get("never") or []) >= set(real_imgs.FORBIDDEN_SUBJECTS),
        f"the forbidden subjects cover {sorted(real_imgs.FORBIDDEN_SUBJECTS)}",
    )
    rep.check(
        str(real.get("aspect_ratio_policy")) == real_imgs.ASPECT_POLICY,
        f"a real image is fitted `{real_imgs.ASPECT_POLICY}`: never cropped to a slot",
    )
    sourcing = proposed.get("figures", {}).get("real_sourcing") or {}
    rep.check(
        str(sourcing.get("aspect_ratio_policy")) == real_imgs.ASPECT_POLICY,
        "the figure real-sourcing policy matches the module",
    )
    rep.check(
        set(sourcing.get("licence_allowlist") or []) == set(real_imgs.ALLOWED_LICENCES),
        f"the declared licence allow-list is the enforced one ({len(real_imgs.ALLOWED_LICENCES)} tokens)",
    )
    rep.check(
        not (sourcing.get("pending") or []),
        "no real-image work item is still pending",
    )
    rep.check(
        Path(str(sourcing.get("manifest") or "")).exists(),
        f"the fetch-and-attribute script exists ({sourcing.get('manifest')})",
    )
    rep.check(
        Path(
            str(real.get("queries") or "configs/content/real_image_queries_v1.yaml")
        ).exists(),
        "the discovery queries file exists",
    )
    # D67: the human gate. Its tool must exist, the decision must be attributable, and
    # there must be no bulk-clearing path -- a flag that clears a directory at once is
    # the same as having no gate.
    curation = real.get("curation") or {}
    rep.check(
        Path(str(curation.get("tool") or "")).is_file(),
        f"the review tool exists ({curation.get('tool')})",
    )
    rep.check(
        {"approved_by", "approved_on"} <= set(curation.get("approval_requires") or []),
        "a clearance must name a person and a date (approved_by, approved_on)",
    )
    rep.check(
        bool(curation.get("per_image_decision")),
        "clearance is decided per image, not per collection",
    )
    rep.check(
        curation.get("bulk_approval") is False,
        "there is no bulk-approval path (no --approve-all)",
    )
    rep.check(
        str(curation.get("release_flag") or "") == "--require-approved",
        "the renderer's release flag is named in the config",
    )

    # ---- register agreement ---------------------------------------------- #
    print("\nagreement with register_v1.yaml")
    image_share: dict[str, float] = {}
    table_domains: list[str] = []
    for name, spec in (register.get("domains") or {}).items():
        if not isinstance(spec, dict):
            continue
        if "image_share" not in spec:
            rep.check(False, f"{name}: image_share missing from the register")
            continue
        share = float(spec["image_share"])
        image_share[str(name)] = share
        rep.check(0.0 <= share <= 1.0, f"{name}: image_share in [0,1] ({share})")
        if int(spec.get("tables_expected", 0)) == 1:
            table_domains.append(str(name))
    rep.check(
        len(image_share) == len(domains),
        f"every domain declares an image share ({len(image_share)}/{len(domains)})",
    )
    rep.check(
        image_share.get("manga") == 1.0,
        f"manga is fully image-bearing as the matrix assumes ({image_share.get('manga')})",
    )
    rep.check(
        len(table_domains) >= 4,
        f"table-native domains are declared ({len(table_domains)}: {', '.join(table_domains)})",
    )

    # ---- profiles vs the effect registry --------------------------------- #
    print("\ndegradation profiles")
    rep.check(
        set(profiles) >= {"P0", "P1a", "P1b"}, f"profiles present ({sorted(profiles)})"
    )
    rep.check(profiles.get("P0", {}).get("effects") == [], "P0 is the identity control")
    rep.check(
        profiles.get("P0", {}).get("benchmark_construction") == [],
        "P0 promises no construction effects",
    )
    used: set[str] = set()
    tokens_used: set[str] = set()
    for name, profile in profiles.items():
        for spec in profile.get("effects") or []:
            effect = str(spec["name"])
            used.add(effect)
            rep.check(
                effect in aug.EFFECTS, f"{name}: effect {effect} exists in the registry"
            )
            prob = float(spec.get("probability", -1))
            rep.check(
                0.0 <= prob <= 1.0, f"{name}/{effect}: probability in [0,1] ({prob})"
            )
            if name != "P0":
                token = str(spec.get("benchmark_token") or "")
                tokens_used.add(token)
                rep.check(bool(token), f"{name}/{effect}: carries a benchmark token")
                rep.check(
                    bool(spec.get("params")), f"{name}/{effect}: declares severity ranges"
                )
                rep.check(
                    all(
                        isinstance(v, list) and len(v) == 2
                        for k, v in (spec.get("params") or {}).items()
                        if k not in {"side", "stain_count"}
                    ),
                    f"{name}/{effect}: numeric severities are [min, max] ranges",
                )
        promise = {str(t) for t in (profile.get("benchmark_construction") or [])}
        actual = {str(s.get("benchmark_token")) for s in (profile.get("effects") or [])}
        rep.check(
            promise == actual, f"{name}: benchmark_construction matches its effect tokens"
        )
    unapproved = {str(k) for k in (proposed.get("unapproved_effects") or {})}
    rep.check(
        unapproved == set(aug.UNAPPROVED_EFFECTS),
        f"unapproved_effects matches the registry ({sorted(unapproved)})",
    )
    rep.check(
        not (used & unapproved),
        f"no unapproved effect is used by a profile ({sorted(used & unapproved)})",
    )
    rep.check(
        set(aug.EFFECTS) == used | unapproved,
        "every registered effect is either used by a profile or explicitly unapproved",
    )
    rep.check(
        all(str(v).strip() for v in (proposed.get("unapproved_effects") or {}).values()),
        "each unapproved effect carries the description a reviewer needs",
    )
    admission = proposed.get("effect_admission") or {}
    # Effects a profile carries are admitted by construction; the block below exists to
    # record the reasoned decision for the ones that are *not* in any profile.
    decisions = {
        str(k): str((v or {}).get("decision") if isinstance(v, dict) else v)
        for k, v in admission.items()
        if k not in {"policy", "revisit_if"}
    }
    rep.check(
        set(decisions) <= set(aug.EFFECTS),
        f"every admission decision names a registered effect ({sorted(set(decisions) - set(aug.EFFECTS))})",
    )
    rep.check(
        all(d in {"selected", "not_selected"} for d in decisions.values()),
        "every admission decision is selected or not_selected",
    )
    rep.check(
        unapproved <= set(decisions),
        f"every effect held out of every profile has a recorded decision ({sorted(unapproved)})",
    )
    rep.check(
        {k for k, d in decisions.items() if d == "not_selected"} == unapproved,
        "the not_selected effects are exactly the ones no profile carries",
    )
    rep.check(
        all(
            str((v or {}).get("reason", "")).strip()
            for k, v in admission.items()
            if isinstance(v, dict) and k not in {"policy", "revisit_if"}
        ),
        "each admission decision states its reason",
    )
    rep.check(
        bool(str(admission.get("policy", "")).strip()),
        "the admission policy is stated in the matrix itself",
    )
    always = [
        str(s["name"])
        for s in profiles.get("P1a", {}).get("effects") or []
        if float(s.get("probability", 0)) == 1.0
    ]
    rep.check(len(always) >= 2, f"P1a has always-on baseline effects ({always})")
    p1a_effects = {
        s["name"]: s["params"] for s in profiles.get("P1a", {}).get("effects", [])
    }
    dot_range = p1a_effects.get("speckle", {}).get("count") or []
    rep.check(
        len(dot_range) == 2
        and 0 <= dot_range[0] <= dot_range[1] <= aug.MAX_DOTS_PER_PAGE,
        "P1a sets a whole-page dust count within the renderer's cap",
    )
    rep.check(
        p1a_effects.get("aging", {}).get("stain_count") == [0, 0],
        "P1a aging adds color and fade without additional spots",
    )

    # ---- page-style variation, signatures, assets ------------------------ #
    print("\npage-style variation, signatures, assets")
    variation = proposed.get("variation") or {}
    rep.check(bool(variation), "a per-page variation block exists")
    rep.check(
        int(variation.get("layout_variants", 0)) >= 1,
        f"layout_variants is at least 1 ({variation.get('layout_variants')})",
    )
    for key in ("two_column_share", "italic_share", "border_share"):
        value = float(variation.get(key, -1))
        rep.check(0.0 <= value <= 1.0, f"variation.{key} is a share ({value})")
    fig_lo = float(variation.get("figure_scale_min", 0))
    fig_hi = float(variation.get("figure_scale_max", 0))
    rep.check(
        0.5 <= fig_lo <= fig_hi <= 1.5,
        f"drawn figure scale band is sane ({fig_lo}-{fig_hi})",
    )
    rep.check(
        [str(c) for c in (variation.get("inks") or [])] == list(sty.INK_COLOURS),
        "declared inks equal persdocbench.render.style.INK_COLOURS",
    )
    sig = proposed.get("signatures") or {}
    rep.check(
        set(sig.get("domains") or []) <= set(tpl.DOMAIN_TEMPLATE),
        "every signed domain is a domain the renderer knows",
    )
    sig_share = float(sig.get("share", 0))
    rep.check(0.0 < sig_share <= 1.0, f"signature share is a share ({sig_share})")
    width_frac = [float(v) for v in (sig.get("width_frac") or [])]
    rep.check(
        len(width_frac) == 2 and 0.02 <= width_frac[0] < width_frac[1] <= 0.6,
        f"signature width fraction is a bounded band ({width_frac})",
    )
    assets = proposed.get("assets") or {}
    roots = assets.get("roots") or {}
    rep.check(
        set(roots) == {"texture", "signature", "logos"},
        f"asset roots declared ({sorted(roots)})",
    )
    rep.check(
        isinstance(assets.get("logos_used"), bool) and bool(assets.get("logos_licences_admitted")),
        "logo use declares a local archive policy and a licence allowlist",
    )
    rep.check(
        float(assets.get("texture_max_dark_share", 1.0)) == float(ast.MAX_DARK_SHARE),
        f"texture dark-share cap equals ast.MAX_DARK_SHARE ({ast.MAX_DARK_SHARE})",
    )
    rep.check(
        set(assets.get("usage") or {}) == {"texture", "signature"},
        f"each asset kind declares its use ({sorted(assets.get('usage') or {})})",
    )
    summary = ast.licence_summary()
    print(
        f"  asset pools on this host: texture="
        f"{summary['texture']['count']} signature={summary['signature']['count']} "
        f"(writers={summary['signature']['writers']}) logos=not used"
    )

    # ---- benchmark contract ---------------------------------------------- #
    print("\nbenchmark contract")
    tokens = _benchmark_tokens(bench)
    rep.check(
        set(tokens) >= {"P1a", "P1b"},
        f"benchmark names the two conditions ({sorted(tokens)})",
    )
    for condition in ("P1a", "P1b"):
        covered = {
            str(spec["benchmark_token"])
            for spec in (profiles.get(condition, {}).get("effects") or [])
        }
        rep.check(
            covered == tokens.get(condition, set()),
            f"{condition}: rendering tokens == benchmark construction ({len(covered)} effects)",
        )
    bench_conditions = {str(k) for k in (bench.get("conditions") or {})}
    rep.check(
        set(conditions) | {"P2"} <= bench_conditions,
        f"rendering conditions are in the benchmark ({conditions} + P2)",
    )
    bench_p0 = (bench.get("conditions") or {}).get("P0", {})
    rep.check(
        str(bench_p0.get("dpi")) == str(fixed.get("dpi_render")),
        f"render DPI matches the benchmark's P0 DPI ({fixed.get('dpi_render')})",
    )
    p2 = (bench.get("conditions") or {}).get("P2", {})
    rep.check(
        int(p2.get("pages_core", 0)) > 0,
        f"benchmark carries the P2 physical capture plan ({p2.get('pages_core')} pages)",
    )

    # ---- gallery and physical capture ------------------------------------ #
    print("\ngallery and physical capture")
    gallery = cfg.get("gallery") or {}
    rep.check(
        int(gallery.get("pages_per_domain", 0)) >= 3,
        f"gallery covers >= 3 pages per domain ({gallery.get('pages_per_domain')})",
    )
    rep.check(
        set(gallery.get("conditions") or []) <= set(profiles),
        f"gallery conditions exist in the profiles ({gallery.get('conditions')})",
    )
    rep.check(
        isinstance(gallery.get("seed"), int),
        f"gallery seed is fixed ({gallery.get('seed')})",
    )
    phys = proposed.get("physical_capture") or {}
    rep.check(phys.get("planned") is True, "P2 print-and-capture is planned")
    rep.check(
        bool(phys.get("pending")), f"P2 open items are listed ({phys.get('pending')})"
    )

    # An amendment that points at a report which does not exist is a promise, not a
    # record: the claim and the document that carries its evidence must travel together.
    for amend in amendments:
        report = str(amend.get("report") or "")
        rep.check(bool(report), f"amendment {amend.get('id')} names its report")
        rep.check(
            (ROOT / report).is_file(),
            f"amendment {amend.get('id')} report exists ({report})",
        )
        decisions = amend.get("decisions") or (
            [amend["decision"]] if amend.get("decision") else []
        )
        rep.check(
            bool(decisions),
            f"amendment {amend.get('id')} names the decision row(s) it implements",
        )
        rep.check(
            all(str(d).strip() for d in decisions),
            f"amendment {amend.get('id')} decision rows are named ({decisions})",
        )

    print()
    if rep.errors:
        print(f"{RED}{len(rep.errors)} check(s) failed{RESET}")
        return 1
    print(f"{GREEN}rendering matrix is internally consistent{RESET}")
    if rep.notes:
        print(f"{YELLOW}{len(rep.notes)} note(s){RESET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
