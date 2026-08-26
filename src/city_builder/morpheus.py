"""Handing a reconstructed splat to Morpheus, and taking the frames back.

`Morpheus <https://nianticlabs.github.io/morpheus/>`_ (Niantic, CVPR 2025)
stylises a Gaussian splat by rendering RGBD views of it, running an RGBD
diffusion model over those views, and re-splatting the result. Autoregressive:
one frame is generated outright and the rest are warped forward from it and
inpainted where the warp leaves holes, which is what keeps a whole trajectory
agreeing with itself.

That last part is the reason to reach for it here. A reconstruction returns a
building that is *right* — openings modelled, unseen sides built — and reads a
little clean: the grime, the reflections and the surface grain of the photograph
it came from do not survive into the splat. Fixing that per view is the failure
this package has already measured twice: invention that is not consistent
between views dies in the average. Morpheus's whole design is the consistency.

**Licence.** Morpheus is released for **non-commercial use only**
(``LICENSE`` in its repository; anything else goes through
https://www.nianticspatial.com/partner-with-us). That is the same constraint
that put Difix3D+ and GaussianCity aside earlier, so this stage is opt-in and
nothing else in the package depends on it.

**What is bridged, and what is not.** Morpheus wants three things — nerfstudio
renders, a dataparser transform, and a camera path — and none of them requires
nerfstudio to *produce*: :func:`export_views` writes all three from a splat and
a set of this package's own cameras. Its resplatting step does want nerfstudio,
and is deliberately left off: the geometry here is already surveyed and
:mod:`city_builder` has a bake that holds geometry frozen and moves only colour,
which is a better fit than fitting a fresh splat to stylised frames.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
from collections.abc import Sequence
from typing import Any

import numpy as np

#: Morpheus reads poses as OpenGL camera-to-world and converts with this
#: matrix; it is its own inverse, so the same one writes them out.
GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])

#: Where the checkout lives. Its own environment: python 3.10, torch 2.1.2 on
#: CUDA 11.8, which is neither this package's nor SAM 3D's.
MORPHEUS_ROOT = os.environ.get("MORPHEUS_PATH", "/home/masaya/workspace/morpheus")


def camera_path(views: Sequence[np.ndarray], *, width: int, height: int,
                focal: float) -> dict[str, Any]:
    """This package's OpenCV view matrices as a nerfstudio camera path.

    Two conversions, both easy to get backwards. The poses go out as
    camera-to-world where ours are world-to-camera, and in OpenGL axes where
    ours are OpenCV. And the field of view is written rather than the focal
    length, because that is what Morpheus reads — through ``height``, despite
    being named for x, so a square frame is the only shape that means one
    thing.
    """
    fov = math.degrees(2 * math.atan(height / (2 * focal)))
    frames = []
    for view in views:
        cam_to_world = np.linalg.inv(np.asarray(view, dtype=float)) @ GL_TO_CV
        frames.append({"camera_to_world": [float(v) for v in cam_to_world.reshape(-1)],
                       "fov": fov, "aspect": width / height})
    return {"camera_path": frames, "render_height": height, "render_width": width,
            "fps": 24, "seconds": len(frames) / 24}


def dataparser_transform(transform: np.ndarray | None = None,
                         scale: float = 1.0) -> dict[str, Any]:
    """The nerfstudio transform record, identity by default.

    nerfstudio recentres and rescales a scene it has trained on, and Morpheus
    carries that record so it can undo it. Nothing here was trained: the splats
    and the cameras are already in the same surveyed metres, so the honest
    record is the identity, and the alternative — inventing a normalisation to
    look more like a nerfstudio run — would only have to be undone later.
    """
    matrix = np.eye(4) if transform is None else np.asarray(transform, dtype=float)
    return {"transform": [[float(v) for v in row] for row in matrix[:3]],
            "scale": float(scale)}


def export_views(rgb: Sequence[np.ndarray], depth: Sequence[np.ndarray],
                 views: Sequence[np.ndarray], out_dir: str, *,
                 focal: float) -> dict[str, str]:
    """Write renders, poses and transform where the Morpheus pipeline expects.

    ``depth`` is metric depth per pixel as rendered, one ``.npy`` per frame
    beside its ``.png`` — Morpheus reads the pair by index, so a missing depth
    is a silently shortened trajectory rather than an error.
    """
    from PIL import Image

    renders = os.path.join(out_dir, "renders")
    os.makedirs(renders, exist_ok=True)
    if len(rgb) != len(depth) or len(rgb) != len(views):
        raise ValueError(f"{len(rgb)} frames, {len(depth)} depths, {len(views)} poses")

    height, width = np.asarray(rgb[0]).shape[:2]
    for index, (colour, distance) in enumerate(zip(rgb, depth)):
        Image.fromarray(np.asarray(colour, dtype=np.uint8)).save(
            os.path.join(renders, f"{index:05d}_rgb.png"))
        np.save(os.path.join(renders, f"{index:05d}_depth.npy"),
                np.asarray(distance, dtype=np.float32))

    paths = {
        "renders": renders,
        "camera_path": os.path.join(out_dir, "camera_path.json"),
        "transform": os.path.join(out_dir, "dataparser_transforms.json"),
    }
    with open(paths["camera_path"], "w") as handle:
        json.dump(camera_path(views, width=width, height=height, focal=focal), handle)
    with open(paths["transform"], "w") as handle:
        json.dump(dataparser_transform(), handle)
    return paths


def stylise(paths: dict[str, str], out_dir: str, prompt: str, *,
            negative_prompt: str = "", root: str | None = None,
            python: str | None = None, noise_strength: float = 0.95,
            controlnet_strength: float = 0.5, guidance_scale: float = 12.5,
            group_of_pictures: int = 20, extra: Sequence[str] = ()) -> list[str]:
    """Run the Morpheus pipeline over exported views, in its own environment.

    A subprocess rather than an import: Morpheus pins torch 2.1.2 on CUDA 11.8
    against this package's much newer build, and the two cannot share a process.
    Resplatting stays off — see the module docstring — so what comes back is
    frames, and the caller bakes them onto the geometry it already trusts.
    """
    root = root or MORPHEUS_ROOT
    python = python or os.path.join(root, ".venv", "bin", "python")
    command = [
        python, "-m", "morpheus.pipeline",
        "--prompt", prompt,
        "--negative-prompt", negative_prompt,
        "--input-renders-path", paths["renders"],
        "--input-transform-json-path", paths["transform"],
        "--input-camera-paths-path", paths["camera_path"],
        "--output-data-path", out_dir,
        "--noise-strength", str(noise_strength),
        "--controlnet-strength", str(controlnet_strength),
        "--guidance-scale", str(guidance_scale),
        "--group-of-pictures-size", str(group_of_pictures),
        "--no-run-resplatting",
        *extra,
    ]
    os.makedirs(out_dir, exist_ok=True)
    subprocess.run(command, cwd=root, check=True,
                   env={**os.environ, "PYTHONPATH": os.path.join(root, "src")})
    return sorted(os.path.join(out_dir, name) for name in os.listdir(out_dir)
                  if name.endswith((".png", ".jpg")))
