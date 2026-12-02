"""The supported LaTeX fragment for generated display equations."""

from __future__ import annotations

import re
from typing import Any

_COMMANDS = frozenset({
    "frac", "sqrt", "sum", "prod", "int", "lim", "log", "ln", "exp", "sin", "cos", "tan",
    "min", "max", "partial", "nabla", "infty", "cdot", "times", "pm", "leq", "geq", "neq",
    "approx", "left", "right", "mathrm", "mathbf", "mathcal", "alpha", "beta", "gamma",
    "delta", "epsilon", "theta", "lambda", "mu", "pi", "rho", "sigma", "tau", "phi",
    "omega", "Delta", "Gamma", "Lambda", "Omega", "Pi", "Sigma", "Phi", "Theta",
    "overline", "vec",
})
_JSON_ESCAPES = str.maketrans({"\b": r"\b", "\f": r"\f", "\r": r"\r", "\t": r"\t"})


def latex_fragment(raw: Any) -> str:
    if not isinstance(raw, str):
        return ""
    text = raw.translate(_JSON_ESCAPES).strip().removeprefix("$$").removesuffix("$$").strip()
    if not 1 <= len(text) <= 240 or not re.fullmatch(r"[A-Za-z0-9 \\{}_^=+*/.,|:<>!()\[\]-]+", text):
        return ""
    if any(name not in _COMMANDS for name in re.findall(r"\\([A-Za-z]+)", text)):
        return ""
    if "\\" in re.sub(r"\\[A-Za-z]+|\\[ ,!]", "", text):
        return ""
    depth = 0
    for char in text:
        depth += (char == "{") - (char == "}")
        if not 0 <= depth <= 8:
            return ""
    return text if depth == 0 else ""
