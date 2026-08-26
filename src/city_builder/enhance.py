"""Putting the grain back on a reconstruction, without moving anything.

An image-to-3D model returns a building that is *right* and reads a little
clean. The staining, the reflections and the surface grain of the photograph it
was made from do not survive into the splats — the model's prior smooths them,
and the result is a correct building that looks like a game asset.

The obvious fix is to run an image model over rendered views and bake the
result back, and this package measured that failing: over a street bake,
per-view invention averaged out and detail fell from 2.49 to 2.16. So it is
worth saying exactly what changed before it worked, because the difference is
the whole method.

**The geometry is correct first.** The earlier attempt edited views of a rough
cloud, so each view's answer disagreed about where things were, and averaging
disagreements is how detail dies. Editing views of a reconstruction that
already has its openings and its massing right gives every view the same
surface to decorate.

**And the strength is low.** At 0.25 the model adds texture; at the strengths
that failed it was re-imagining the wall. Measured on one building: the
reconstruction scores 2.29, the enhanced views 2.78, and what survives the bake
is 2.53 — about half the gain, and above where it started rather than below.

**Nothing but colour is free.** Positions, sizes and orientations came from the
reconstruction and from the plot it was fitted to; letting an optimiser move
them would hand back the footprint guarantee that
:mod:`city_builder.splats` exists to keep. Only the DC colour and the opacity
are optimised, which is also why this cannot introduce the drift that
text-driven stylisation does.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

#: The DC term of a zeroth-order spherical harmonic, which is all these
#: reconstructions carry — hence no band rotation anywhere in this module.
SH_C0 = 0.28209479177387814

#: What to ask for, per kind of thing on the street. A facade prompt over a
#: tree asks the model to find windows in a canopy, and at a low strength it
#: obliges with something window-shaped.
PROMPTS = {
    "building": ("photograph of a real building facade, weathered concrete and "
                 "tile, rain staining, dirt in the joints, glass reflections in "
                 "the windows, fine surface grain, overcast daylight, sharp focus"),
    "tree": ("photograph of a real street tree, individual leaves and twigs, "
             "depth and shadow inside the canopy, rough bark on the trunk, "
             "overcast daylight, sharp focus"),
    "pole": ("photograph of a real concrete utility pole, cable markings and "
             "staining on the concrete, steel fittings, insulators, weathered "
             "metal, overcast daylight, sharp focus"),
}

#: Rejecting the look the reconstruction already has, rather than the usual
#: list of things that are not buildings.
NEGATIVE = ("cgi, render, clean, plastic, smooth, cartoon, illustration, "
            "blurry, oversaturated, text, watermark")

#: Texture, not reinvention. Above roughly 0.4 the model stops decorating this
#: building and starts proposing a different one, and different ones do not
#: agree between views.
ENHANCE_STRENGTH = 0.25


def orbit_cameras(points, count: int, *, radius: float = 1.15,
                  rise: float = 0.42) -> list[np.ndarray]:
    """Views all the way round an object, framed from its own extent.

    Percentiles rather than extremes set the frame: a reconstruction carries
    strays, and one of them at the far end of the scene would push the whole
    orbit out until the building was a speck.
    """
    from city_builder.splats import look_at_opencv

    cloud = np.asarray(points, dtype=float)
    low, high = np.percentile(cloud, 1, axis=0), np.percentile(cloud, 99, axis=0)
    centre, span = (low + high) / 2, float(np.max(high - low))
    cameras = []
    for index in range(count):
        angle = 2 * math.pi * index / count
        eye = centre + np.array([math.cos(angle) * span * radius,
                                 math.sin(angle) * span * radius,
                                 span * rise])
        cameras.append(look_at_opencv(eye, centre))
    return cameras


def surface_detail(rgb) -> float:
    """How much fine surface there is inside a render's silhouette.

    A Laplacian, which is a poor way to choose *between* candidate pictures —
    it prefers pitted concrete to a row of windows, which is a mistake this
    package has made — and a fair way to ask whether the same building gained
    or lost texture, which is all it is used for here.
    """
    from PIL import Image
    from scipy.ndimage import laplace

    frame = np.asarray(rgb)
    grey = np.asarray(Image.fromarray(frame).convert("L"), dtype=np.float32)
    on_object = frame.astype(np.float32).std(axis=2) > 2
    return float(np.abs(laplace(grey))[on_object].mean()) if on_object.any() else 0.0


def bake_colour(state: dict[str, Any], cameras: Sequence[np.ndarray], intrinsics,
                targets, *, width: int, height: int, background,
                steps: int = 150, lr: float = 0.02) -> dict[str, Any]:
    """Fit colour and opacity to the enhanced views. Everything else is frozen.

    ``state`` holds torch tensors for ``means``, ``quats``, ``scales``, ``dc``
    and ``opacity``; the two that are optimised come back with gradients on
    them and the rest are returned untouched. Opacity moves at a tenth of the
    colour's rate — it is the one parameter that can hide a disagreement
    between views by making the surface vanish, and it should have to work for
    it.
    """
    import torch
    from gsplat import rasterization

    state["dc"].requires_grad_(True)
    state["opacity"].requires_grad_(True)
    optimiser = torch.optim.Adam([{"params": state["dc"], "lr": lr},
                                  {"params": state["opacity"], "lr": lr * 0.1}])
    stack = torch.as_tensor(np.stack(targets), dtype=torch.float32,
                            device=state["dc"].device)
    history = []
    for _ in range(steps):
        optimiser.zero_grad()
        loss = torch.zeros((), device=state["dc"].device)
        for index, view in enumerate(cameras):
            rendered, _, _ = rasterization(
                state["means"], state["quats"], state["scales"],
                torch.sigmoid(state["opacity"]),
                torch.clamp(0.5 + SH_C0 * state["dc"], 0, 1),
                torch.as_tensor(view, device=state["dc"].device)[None],
                torch.as_tensor(intrinsics, device=state["dc"].device)[None],
                width, height, backgrounds=background)
            loss = loss + (rendered[0] - stack[index]).abs().mean()
        mean_loss = loss / len(cameras)
        mean_loss.backward()
        optimiser.step()
        history.append(float(mean_loss))
    return {"loss": history, "state": state}
