"""Turning a massing render into a photograph a reconstruction can use.

The division of labour is the one the rest of this package already keeps: the
map is trusted for geometry, an image model for appearance. What this module
holds is the three things that had to be got right before the appearance half
worked at all, each of which was got wrong first.

**No depth control.** The obvious rig is img2img under a depth ControlNet, and
it produces windowless concrete slabs. The massing's windows are *painted
texture*, not modelled openings, so the depth map is blank across them: asked
to repaint seventy per cent with "flat" as the only structure it was given, the
model returns a flat thing. All six candidates for one six-storey block came
back as slabs. :func:`city_builder.reconstruct.restyle` holds the plan and the
height by starting from the massing's own latent instead, and needs no control.

**Say what the building is.** :func:`city_builder.reconstruct.describe` puts
the storey count and the plan proportion in the prompt, which is exactly what a
six-storey block coming back as a box was missing — and then CLIP's 77-token
limit threw those facts away, because the style sat in front of them and the
prompt was cut at "6 storeys and". :func:`building_prompt` puts the facts first
and trims the style to fit; :func:`prompt_tokens` is why the trimming can be
checked rather than hoped for.

**Rank by what was missing.** The first selection metric was high-frequency
energy, and it chose the slabs: pitted concrete is high frequency and a row of
windows is not. :func:`window_score` counts openings instead, and the massing's
own count is the target — the closest wins, not the largest, because a facade
with three times the windows it should have is also wrong.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

#: What the image model is asked to make, after the facts about the building.
#: Every clause is paid for out of a 77-token budget, so this is short and
#: spent on what a slab lacks: rows of windows first, then materials.
STREET_STYLE = ("rows of aluminium-framed windows, precast concrete facade, "
                "rain staining, shopfronts at street level, roof railings and "
                "air-conditioning units, overcast day, one free-standing "
                "building, whole roof visible, plain background")

#: A checkpoint trained on photographs rather than on everything. Swapping the
#: weights is half the answer: at a denoise of 0.55 the massing's own rendered
#: surface survives whichever model paints over it, so the strength has to come
#: up as well. The official refiner was tried at 0.25 and rejected — it tore
#: holes in walls.
PHOTOREAL_MODEL = "SG161222/RealVisXL_V4.0"
PHOTOREAL_STRENGTH = 0.70

#: Bare cylinders and octahedra carry less worth keeping than a building does,
#: so street furniture is denoised harder — but not much harder. At 0.85 a pole
#: stopped being *this* pole in *this* frame and became a stock photograph of
#: one, cropped and against the sky, which is useless to a reconstruction.
FURNITURE_STRENGTH = 0.75


def building_prompt(plot: dict[str, Any], *, floor_height: float = 3.5,
                    style: str = STREET_STYLE) -> str:
    """What this building is, first, then how it should look.

    The metres are dropped and the storey count kept. An image model has no
    scale, "6 storeys" is a constraint it can act on, and the budget the two
    would share is better spent on the style — which is the only place the
    photograph comes from.
    """
    from city_builder.reconstruct import plan_dimensions

    long_side, short_side = plan_dimensions(plot["footprint"])
    floors = max(1, round(float(plot["height"]) / floor_height))
    ratio = long_side / max(short_side, 1e-6)
    shape = ("almost square in plan" if ratio < 1.25
             else f"{ratio:.1f} times as wide as deep")
    return (f"photograph of a {floors}-storey Japanese urban commercial building, "
            f"{long_side:.0f} by {short_side:.0f} m in plan, {shape}, "
            f"{floors} {style}")


def prompt_tokens(prompt: str) -> int:
    """How many tokens the text encoder will actually read of this prompt.

    Worth measuring rather than assuming: CLIP stops at 77 and says nothing
    about it, so a prompt that grew past the limit silently loses whatever was
    written last — which, in the arrangement this module rejects, was every
    fact about the building.
    """
    from transformers import CLIPTokenizer

    tokenizer = CLIPTokenizer.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0", subfolder="tokenizer")
    return len(tokenizer(prompt)["input_ids"])


def window_score(rgb, mask) -> float:
    """Roughly how many window-sized openings sit inside the silhouette.

    Not a sharpness measure. What separates a building from a slab is openings
    — dark, compact, repeated — and a slab of pitted concrete beats a facade on
    any measure of high-frequency energy. Measured over one street: slabs score
    7 to 36, buildings 43 to 74, and the massing they came from 55.
    """
    from PIL import Image
    from scipy import ndimage

    grey = np.asarray(Image.fromarray(np.asarray(rgb)).convert("L"), dtype=np.float32)
    inside = np.asarray(mask, dtype=bool)
    body = grey[inside]
    if body.size < 100:
        return 0.0
    # Relative to this building's own wall: an opening is dark against what
    # surrounds it, and buildings are not all the same brightness.
    dark = (grey < np.percentile(body, 35)) & inside
    labels, count = ndimage.label(dark)
    if count == 0:
        return 0.0
    area = float(inside.sum())
    sizes = ndimage.sum(dark, labels, range(1, count + 1))
    return float(((sizes > area * 2e-4) & (sizes < area * 2e-2)).sum())


def choose_portrait(scores: Sequence[float], target: float,
                    *, floor: float = 0.5) -> int:
    """Which candidate to keep, given each one's opening count and the massing's.

    Half the massing's openings is the line between a building and a slab.
    Above it the closest count wins rather than the largest: the massing knows
    how many windows this building has, and a facade with twice that many is a
    different building, not a better photograph of this one.
    """
    if not len(scores):
        raise ValueError("no candidates to choose from")
    alive = [i for i, s in enumerate(scores) if s >= floor * target]
    if not alive:
        alive = list(range(len(scores)))
    return min(alive, key=lambda i: abs(scores[i] - target))
