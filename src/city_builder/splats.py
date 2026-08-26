"""Standing a reconstructed object on the plot the map says it occupies.

A reconstruction comes back in a frame of its own — unit-ish, centred on
nothing, facing wherever the photograph faced — and the scene it has to join is
surveyed. Placing it is three decisions, and the order matters.

**The boundary first.** A footprint IoU is the obvious score and the wrong one:
it cannot tell a building that spills over its boundary from one that sits
short of it, and only one of those puts a wall in the road. Measured on one
street, a reconstruction scored 0.985 while standing 1.21 m into the pavement
and another scored 0.789 doing the same 1.32 m. So the test is
:func:`city_builder.fitting.overhang`, and the answer when it fails is
:func:`seat_inside` — shrink until it clears — rather than throwing the
reconstruction away.

**Then which way round.** An image-to-3D model has one face it was shown and
three it invented, and a fit that solves yaw on overlap alone cannot tell them
apart: over a plot 21.5 by 21.2 m it is very nearly free to choose, and it put
an invented back wall in the shot. Half a turn away the same mesh had window
rows and a shopfront band. Whatever picks the yaw has to look at the picture.

**Then the gaussians themselves.** :func:`turn_and_scale` rotates each splat's
own orientation and scales its size, not only where it sits. Moving the
positions alone is a real and tempting bug — one model repository's own helper
does exactly that — and it renders a building as a thicket of needles, because
every splat ends up pointing the way it did before the building turned.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

#: The fields a 3D Gaussian Splatting ply carries, in the order they are written.
#: No ``f_rest_*``: the reconstructions here are DC-only, which is also why a
#: rotation needs no spherical-harmonic rotation to go with it.
SPLAT_FIELDS = (
    "x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2",
    "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3",
)


def look_at_opencv(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """A world-to-camera matrix in the convention this package renders in.

    OpenCV: +z forward, y down. Worth having in one place, because the
    alternative is the one everybody writes from memory — OpenGL's -z forward,
    y up — and it does not fail loudly. Handed to gsplat it renders an empty
    frame; handed to nvdiffrast it renders garbage; and either way the mistake
    reads as a broken camera rather than as a convention.
    """
    eye = np.asarray(eye, dtype=float)
    target = np.asarray(target, dtype=float)
    up = np.asarray(up, dtype=float)
    forward = target - eye
    forward /= np.linalg.norm(forward)
    if abs(float(np.dot(forward, up))) > 0.99:      # looking along the up axis
        up = np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    cam_to_world = np.eye(4)
    cam_to_world[:3, :3] = np.stack([right, down, forward], axis=1)
    cam_to_world[:3, 3] = eye
    return np.linalg.inv(cam_to_world).astype(np.float32)


def read_splats(path: str) -> dict[str, np.ndarray]:
    """A splat ply as its raw stored fields — logs and logits, not metres."""
    from plyfile import PlyData

    vertex = PlyData.read(path)["vertex"]
    return {name: np.asarray(vertex[name], dtype=np.float64) for name in SPLAT_FIELDS}


def write_splats(path: str, splats: dict[str, np.ndarray]) -> str:
    """Write the fields back out, binary, in the order a reader expects."""
    from plyfile import PlyData, PlyElement

    rows = np.empty(len(splats["x"]), dtype=[(name, "f4") for name in SPLAT_FIELDS])
    for name in SPLAT_FIELDS:
        rows[name] = splats[name]
    PlyData([PlyElement.describe(rows, "vertex")], text=False).write(path)
    return path


def turn_and_scale(splats: dict[str, np.ndarray], *, yaw: float, scale: float,
                   centre: tuple[float, float], target: tuple[float, float],
                   base_z: float, floor_percentile: float = 0.5) -> dict[str, np.ndarray]:
    """Rotate about Z, scale uniformly, and stand the result on ``base_z``.

    ``scale`` is uniform on purpose. Two plan axes can be scaled independently
    and the footprint then fits exactly, but a gaussian is not axis-aligned:
    stretching one axis of the *cloud* does not stretch one axis of each splat,
    so anything anisotropic has to be paid for in the covariances, and a
    building a few per cent short of its plot is a better trade than every
    splat subtly wrong.

    ``floor_percentile`` rather than the minimum decides where the underside
    is: a reconstruction usually carries a few stray splats below the building,
    and standing the mesh on one of them holds the whole thing off the ground.
    """
    turned = dict(splats)
    cos, sin = math.cos(yaw), math.sin(yaw)
    x = splats["x"] - centre[0]
    y = splats["y"] - centre[1]
    turned["x"] = (cos * x - sin * y) * scale + target[0]
    turned["y"] = (sin * x + cos * y) * scale + target[1]
    floor = np.percentile(splats["z"], floor_percentile)
    turned["z"] = (splats["z"] - floor) * scale + base_z

    # Sizes are stored as logs, so a scale is an addition.
    for axis in ("scale_0", "scale_1", "scale_2"):
        turned[axis] = splats[axis] + math.log(scale)

    # And every splat turns with the building. Quaternions are (w, x, y, z).
    half_w, half_z = math.cos(yaw / 2), math.sin(yaw / 2)
    qw, qx, qy, qz = (splats["rot_0"], splats["rot_1"], splats["rot_2"], splats["rot_3"])
    turned["rot_0"] = half_w * qw - half_z * qz
    turned["rot_1"] = half_w * qx - half_z * qy
    turned["rot_2"] = half_w * qy + half_z * qx
    turned["rot_3"] = half_w * qz + half_z * qw
    return turned


def seat_inside(vertices, footprint, *, tolerance: float = 0.02,
                floor: float = 0.70, stretch: float = 0.15) -> tuple[np.ndarray, dict[str, Any]]:
    """Shrink a placed object in plan until it clears its plot. Never grows it.

    Two axes, not one, within ``stretch``. A reconstruction is typically wrong
    in one direction and not the other — measured, 9.7 m across a 7.7 m plot
    but 25.8 m along a 28.7 m one — and a uniform shrink big enough to fix the
    width takes a quarter off a length that was already short. The cap is the
    same fifteen per cent :func:`city_builder.reconstruct.fit_to_footprint`
    allows, and for the same reason: past it the windows stop being square.

    ``floor`` is where this gives up rather than shrinking a building into a
    shed. Needing more than a third off means the reconstruction is not this
    plot's building at all, which the returned ``gave_up`` says out loud.
    """
    from shapely.geometry import MultiPoint, Point, Polygon

    points = np.asarray(vertices, dtype=float)
    plot = Polygon([(float(x), float(y)) for x, y in footprint])
    if not plot.is_valid:
        plot = plot.buffer(0)
    centre = np.array(plot.centroid.coords[0])

    # Measured on the hull's corners only: a building's hull is a few dozen
    # points where its cloud is hundreds of thousands, and nothing interior can
    # be the outermost.
    hull = MultiPoint([tuple(p) for p in points[:, :2]]).convex_hull
    corners = (np.asarray(hull.exterior.coords) if hasattr(hull, "exterior")
               else points[:, :2])

    def outside(sx: float, sy: float) -> float:
        plan = (corners - centre) * np.array([sx, sy]) + centre
        return max((0.0 if plot.covers(Point(q)) else plot.distance(Point(q)))
                   for q in plan)

    if outside(1.0, 1.0) <= tolerance:
        return points, {"scale": [1.0, 1.0], "shrunk_m": 0.0, "gave_up": False}

    # What each axis needs alone, then the anisotropy that implies, clamped.
    plan_lo, plan_hi = corners.min(axis=0), corners.max(axis=0)
    ring = np.asarray(plot.exterior.coords)
    want = np.minimum((ring.max(axis=0) - ring.min(axis=0))
                      / np.maximum(plan_hi - plan_lo, 1e-6), 1.0)
    ratio = float(np.clip(want[0] / max(want[1], 1e-6),
                          1 / (1 + stretch), 1 + stretch))
    axes = np.array([ratio, 1.0]) / max(ratio, 1.0)     # the larger axis keeps u

    low, high = floor, 1.0
    for _ in range(24):                 # ~1e-5 on the scale, well under a mm
        middle = (low + high) / 2
        if outside(*(axes * middle)) <= tolerance:
            low = middle
        else:
            high = middle
    scale = axes * low

    span = points[:, :2].max(axis=0) - points[:, :2].min(axis=0)
    seated = points.copy()
    seated[:, :2] = (points[:, :2] - centre) * scale + centre
    # The height takes the geometric mean of the two, the rule `place` uses: a
    # building 8 % narrower did not get 8 % shorter.
    seated[:, 2] = ((points[:, 2] - points[:, 2].min()) * math.sqrt(scale[0] * scale[1])
                    + points[:, 2].min())
    return seated, {"scale": [round(float(v), 4) for v in scale],
                    "shrunk_m": round(float(np.max(span * (1 - scale))), 3),
                    "gave_up": bool(low <= floor + 1e-6)}


def plan_hull(points, *, keep: float = 99.7, stride: int = 20):
    """A building's outline in plan, robust to the strays a cloud carries.

    The hull of *every* splat is the hull of the worst one. This takes the core
    by percentile first, and then only every ``stride``-th point, because a
    convex hull over a million points is slow and over fifty thousand is the
    same answer.
    """
    from shapely.geometry import MultiPoint

    plan = np.asarray(points, dtype=float)[:, :2]
    low = np.percentile(plan, 100 - keep, axis=0)
    high = np.percentile(plan, keep, axis=0)
    core = plan[(plan[:, 0] >= low[0]) & (plan[:, 0] <= high[0]) &
                (plan[:, 1] >= low[1]) & (plan[:, 1] <= high[1])]
    return MultiPoint([tuple(p) for p in core[::stride]]).convex_hull


def interference(outlines: dict[str, Any], carriageway=None) -> dict[str, Any]:
    """What a placement is actually not allowed to do.

    The footprint line is a *specification of where a building goes*, not a
    wall, and treating it as one costs size for nothing: measured over sixteen
    buildings, a median of 0.60 m past the line, and — because plots have room
    around them — **zero** overlap with a neighbour and **zero** intrusion into
    the carriageway. Shrinking them to the line took up to 14 % off buildings
    that were harming nothing (user's call, 2026-08-26: 「はみ出しても被って
    なきゃいい」).

    So this is the test that decides, and :func:`seat_inside` is the remedy for
    when it fails rather than a step that always runs.
    """
    import itertools

    names = sorted(outlines)
    overlaps = [(round(outlines[a].intersection(outlines[b]).area, 3), a, b)
                for a, b in itertools.combinations(names, 2)
                if outlines[a].intersects(outlines[b])]
    overlaps = [row for row in overlaps if row[0] > 0]
    intrusions = []
    if carriageway is not None:
        intrusions = [(round(outlines[n].intersection(carriageway).area, 3), n)
                      for n in names if outlines[n].intersects(carriageway)]
        intrusions = [row for row in intrusions if row[0] > 0]
    return {"overlaps": sorted(overlaps, reverse=True),
            "intrusions": sorted(intrusions, reverse=True),
            "clear": not overlaps and not intrusions}


def largest_that_fits(points, plot_width: float, plot_depth: float,
                      *, steps: int = 180) -> list[tuple[float, float]]:
    """``(scale, yaw)`` for every half-turn, biggest first.

    Only half a turn is searched. The other half puts the same footprint on the
    plot and differs solely in which face is toward the street, which no
    measure of *fit* can decide — see the module docstring.
    """
    plan = np.asarray(points, dtype=float)[:, :2]
    answers = []
    for step in range(steps):
        yaw = math.pi * step / steps
        cos, sin = math.cos(yaw), math.sin(yaw)
        turned_x = cos * plan[:, 0] - sin * plan[:, 1]
        turned_y = sin * plan[:, 0] + cos * plan[:, 1]
        # Percentiles rather than extremes: strays should not set the size.
        wide = np.percentile(turned_x, 99.5) - np.percentile(turned_x, 0.5)
        deep = np.percentile(turned_y, 99.5) - np.percentile(turned_y, 0.5)
        answers.append((min(plot_width / max(wide, 1e-6),
                            plot_depth / max(deep, 1e-6)), yaw))
    answers.sort(reverse=True)
    return answers
