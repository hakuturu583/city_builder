"""Deciding whether a reconstruction is the thing it was asked for.

Every reconstruction here is made from one picture and then trusted, and most
of them deserve it. Some do not, and the failures are obvious once seen: a
bollard came back as a yellow fingerpost sign, a vending machine as a plain red
box with no front to it. Both were caught by a person looking at a contact
sheet, which does not scale past the first street.

**They fail in two different ways, so there are two gates.** This was measured
on five props whose verdicts were known — three good, two bad — and no single
number separated them:

===================  ======  ========  =========  =======  =======  =======
measure              bin ✓   planter ✓ cabinet ✓  vending ✗ bollard ✗ separates
===================  ======  ========  =========  =======  =======  =======
silhouette IoU        0.656    0.839     0.438     0.901    0.623    no
layout agreement      0.580    0.685     0.442     0.331    0.570    no
**proportion**        1.34     1.44      1.79      1.25     **5.62**  the bollard
**detail kept**       **1.04** **0.76**  **0.73**  **0.31** **0.43**  both
===================  ======  ========  =========  =======  =======  =======

:func:`proportion_error` catches a reconstruction that is a *different object*:
paired by length, the bollard is 5.6x out where nothing good exceeds 1.8. It
says nothing about the vending machine, which is the best-proportioned of all
five and still wrong.

:func:`detail_kept` catches the other kind — the right shape with the surface
missing. It asks how much of the reference picture's fine surface survives into
the reconstruction, seen from whichever way round shows the most. The good ones
keep 0.73 to 1.04 of it and the bad ones 0.31 to 0.43, with clear air between.

Silhouette overlap was tried first and discarded. Normalising each outline to
its own box throws away the aspect ratio, which is the part that knows a pole
from a signpost, and without that it separated nothing.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

#: Paired by length, how far out of proportion a reconstruction may be. Good
#: props measured 1.34 to 1.79; the bollard-as-signpost, 5.62.
PROPORTION_CEILING = 2.5

#: And how much of the reference's surface must survive. Good props kept 0.73
#: to 1.04; the two failures, 0.31 and 0.43.
DETAIL_FLOOR = 0.60


def proportion_error(extent, size) -> float:
    """How far out of proportion a reconstruction is, axes paired by length.

    By length because neither box carries a label: an image-to-3D model answers
    in a unit cube and its axes mean nothing until they are matched to
    something. Longest to longest is the only correspondence available.
    """
    extent = np.sort(np.asarray(extent, dtype=float))[::-1]
    size = np.sort(np.asarray(size, dtype=float))[::-1]
    extent = extent / max(extent[0], 1e-9)
    size = size / max(size[0], 1e-9)
    ratio = np.maximum(extent, 1e-6) / np.maximum(size, 1e-6)
    return float(max(ratio.max(), 1.0 / ratio.min()))


def cropped_detail(rgb, mask) -> float:
    """Fine surface inside a silhouette, measured on the silhouette's own crop.

    Cropped, because a subject occupying a tenth of one frame and half of
    another is not less detailed — it is further away, and the measure should
    not confuse the two.
    """
    from city_builder.enhance import surface_detail

    frame = np.asarray(rgb)
    inside = np.asarray(mask)
    inside = inside > (127 if inside.max() > 1.5 else 0.5)
    ys, xs = np.nonzero(inside)
    if len(xs) < 20:
        return 0.0
    return surface_detail(frame[ys.min():ys.max() + 1, xs.min():xs.max() + 1])


def detail_kept(reference_rgb, reference_alpha, renders) -> float:
    """Fraction of the reference's surface detail the best view of the
    reconstruction still has.

    ``renders`` is an iterable of ``(rgb, alpha)`` from around the object. The
    *best* is taken rather than the mean: a reconstruction is allowed to have a
    plain back — the reference only ever showed it one side — and what is being
    asked is whether the side it was shown survived at all.
    """
    want = cropped_detail(reference_rgb, reference_alpha)
    if want <= 1e-6:
        return 1.0
    best = max((cropped_detail(rgb, alpha) for rgb, alpha in renders), default=0.0)
    return float(best / want)


def verdict(reference_rgb, reference_alpha, renders, *, extent=None, size=None
            ) -> dict[str, Any]:
    """Both gates, and a decision with the reason it was reached."""
    kept = detail_kept(reference_rgb, reference_alpha, renders)
    report: dict[str, Any] = {"detail_kept": round(kept, 3)}
    reasons = []
    if kept < DETAIL_FLOOR:
        reasons.append("the right shape without the surface")
    if extent is not None and size is not None:
        error = proportion_error(extent, size)
        report["proportion"] = round(error, 2)
        if error > PROPORTION_CEILING:
            reasons.append("a different shape")
    report["accepted"] = not reasons
    if reasons:
        report["because"] = " and ".join(reasons)
    return report


def orbit_renders(render_one, count: int = 8):
    """``(rgb, alpha)`` from around an object, for :func:`detail_kept`.

    ``render_one`` takes an azimuth in radians. Separated from the measuring so
    the decision can be tested without a rasteriser.
    """
    return [render_one(2 * math.pi * index / count) for index in range(count)]
