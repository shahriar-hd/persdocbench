"""Gate-4 rendering: page construction, deterministic augmentation, provenance.

Modules
-------
``augment``
    Seeded photometric/geometric degradation of a rendered page image, with
    every realised parameter recorded so an image can be regenerated exactly.
``recipe``
    The per-image rendering recipe: provenance fields, geometry, checksums and
    the validation record that Gate-4 pages must carry.
``templates``
    Layout templates (role -> CSS class) shared by the renderer.
``figures``
    Generated illustration bitmaps for image-bearing pages, with an explicit
    ``figure_source`` so a generated chart is never read as a measurement or as
    a sourced real image.

Nothing here imports WeasyPrint or PyMuPDF: the parts that CI must be able to
test are pure package code with numpy/Pillow only.
"""

from __future__ import annotations

__all__ = ["augment", "figures", "fonts", "recipe", "templates"]
