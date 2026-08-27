"""Laying props out along a street rather than scattering them across it.

The first attempt sampled a grid over the pavement, kept the points that fell
inside it, and turned each prop to face the nearest carriageway. Every part of
that is wrong in the same way: it treats a street as an *area*, and a street is
a **section swept along a line**. Furniture on a real pavement is parallel to
the kerb because it stands on a strip measured from the kerb, and a fence is
parallel to the street because it *is* a line — laid end to end along the
boundary, not scattered along it.

This is the shape every procedural city since Parish and Müller (2001) uses,
and the zoning is the one every street design guide uses: NACTO's sidewalk
divides into a kerb zone, a furnishing zone, a pedestrian through zone and a
frontage zone, and Japan's 道路構造令 fixes an *effective width* that must stay
clear and a 路上施設帯 for the poles and trees. What is implemented here is
that section, measured off the kerb line:

===============  =========================================================
band             what stands there
===============  =========================================================
``furnishing``   the strip along the kerb: a bin, a postbox, a mirror
(through route)  the rest of the footway — **nothing**, that is its job
``plot``         private ground behind the footway: machines, bicycles
``boundary``     the parcel edge: a fence, a hedge, a wall, as *lines*
===============  =========================================================

:mod:`city_builder.furniture` already places poles and trees this way, which is
why they were the two things that never looked wrong.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Stand:
    """Somewhere to put one piece, and which way it faces."""

    x: float
    y: float
    yaw: float          # radians, the direction the piece looks
    along: float        # metres from the start of the line it came from

    @property
    def at(self) -> tuple[float, float]:
        return (self.x, self.y)


def resample(points, step: float = 0.5) -> np.ndarray:
    """A polyline at an even spacing, so headings do not jump at a vertex."""
    points = np.asarray(points, dtype=float)[:, :2]
    if len(points) < 2:
        return points
    legs = np.linalg.norm(np.diff(points, axis=0), axis=1)
    along = np.concatenate([[0.0], np.cumsum(legs)])
    if along[-1] < step:
        return points
    wanted = np.arange(0.0, along[-1], step)
    return np.stack([np.interp(wanted, along, points[:, 0]),
                     np.interp(wanted, along, points[:, 1])], axis=1)


def headings(points) -> np.ndarray:
    """Unit direction of travel at each point of a polyline."""
    points = np.asarray(points, dtype=float)[:, :2]
    step = np.gradient(points, axis=0)
    return step / (np.linalg.norm(step, axis=1, keepdims=True) + 1e-12)


def offset_line(points, distance: float, *, inward: int = 1) -> np.ndarray:
    """The polyline shifted sideways — one band's centre line.

    This is what makes everything parallel by construction. A prop placed on an
    offset of the kerb line inherits the kerb's heading, so a row of bins is
    parallel to the road for the same reason the kerb is.
    """
    points = np.asarray(points, dtype=float)[:, :2]
    direction = headings(points)
    normal = np.stack([-direction[:, 1], direction[:, 0]], axis=1) * inward
    return points + normal * distance


def facing_for(inward: int) -> str:
    """Which way to turn so a prop looks at the carriageway.

    ``inward`` points from the kerb toward the pavement, so a prop standing on
    that side has to turn the *other* way to face the road. Getting it backwards
    is not obvious in a plan and is unmistakable in a render: every vending
    machine and every cabinet stands with its back to the street.
    """
    return "right" if inward > 0 else "left"


def stations(points, spacing: float, *, first: float | None = None,
             jitter: float = 0.0, seed: int = 0,
             facing: str = "left") -> list[Stand]:
    """Evenly spaced places along a line, each looking across it.

    ``spacing`` is centre to centre for point props and piece length for a run,
    which is the whole difference between a row of bollards and a fence.

    ``jitter`` moves a piece *along* the line only. Nudging one sideways is
    what made the first attempt look scattered; a bin that is half a metre
    further down the pavement still lines up with the next one.
    """
    line = np.asarray(points, dtype=float)[:, :2]
    if len(line) < 2 or spacing <= 0:
        return []
    legs = np.linalg.norm(np.diff(line, axis=0), axis=1)
    along = np.concatenate([[0.0], np.cumsum(legs)])
    total = float(along[-1])
    start = spacing / 2 if first is None else first
    if total <= start:
        return []

    rng = np.random.default_rng(seed)
    direction = headings(line)
    turn = math.pi / 2 if facing == "left" else -math.pi / 2
    out = []
    for distance in np.arange(start, total, spacing):
        moved = float(np.clip(distance + rng.uniform(-jitter, jitter), 0.0, total))
        x = float(np.interp(moved, along, line[:, 0]))
        y = float(np.interp(moved, along, line[:, 1]))
        index = int(np.clip(np.searchsorted(along, moved) - 1, 0, len(direction) - 1))
        heading = math.atan2(direction[index, 1], direction[index, 0])
        out.append(Stand(x, y, heading + turn, moved))
    return out


def run_pieces(points, piece: float, *, facing: str = "left") -> list[Stand]:
    """A line covered end to end, for a fence, a hedge or a wall.

    No jitter and no gaps: a boundary treatment is continuous, and the giveaway
    that it was placed as a set of objects is a run of panels at angles to each
    other with daylight between them.
    """
    return stations(points, piece, first=piece / 2, jitter=0.0, facing=facing)


def bands_from_kerb(kerb, *, furnishing: float, walking: float,
                    plot: float, inward: int = 1) -> dict[str, np.ndarray]:
    """The centre line of each band, measured off the kerb.

    ``inward`` is +1 or -1 for which side of the kerb the pavement is on; the
    caller knows, because it knows where the carriageway is.
    """
    line = resample(kerb)
    footway = furnishing + walking
    return {
        "furnishing": offset_line(line, furnishing / 2, inward=inward),
        "plot": offset_line(line, footway + plot / 2, inward=inward),
        "boundary": offset_line(line, footway + plot, inward=inward),
    }


def footprint(stand: Stand, size, *, grow: float = 0.0):
    """The ground a prop actually covers: an oriented rectangle, not a circle.

    A circle around the centre is the easy approximation and the wrong one for
    the thing that matters here. A bicycle is 1.75 m by 0.55 m: as a circle it
    is 0.9 m in every direction, which both refuses places it would fit and
    permits a corner of it over the kerb when it is turned across the band.
    """
    from shapely.geometry import Polygon

    across, deep = float(size[0]) / 2 + grow, float(size[1]) / 2 + grow
    cos, sin = math.cos(stand.yaw), math.sin(stand.yaw)
    corners = []
    for dx, dy in ((-deep, -across), (deep, -across), (deep, across), (-deep, across)):
        corners.append((stand.x + cos * dx - sin * dy, stand.y + sin * dx + cos * dy))
    return Polygon(corners)


class Occupancy:
    """What the ground is already spoken for, and what may never be built on.

    Placement asks this before it places rather than a checker asking afterwards.
    A prop over the carriageway is not a cosmetic fault — it is an obstacle in a
    lane that the map says is clear, and every consumer of the scene believes
    the map.
    """

    def __init__(self, forbidden=None, *, clearance: float = 0.4):
        self.forbidden = forbidden
        self.clearance = clearance
        self.taken: list = []

    def fits(self, stand: Stand, size) -> bool:
        shape = footprint(stand, size)
        if self.forbidden is not None and shape.intersects(self.forbidden):
            return False
        padded = footprint(stand, size, grow=self.clearance)
        return not any(padded.intersects(other) for other in self.taken)

    def take(self, stand: Stand, size) -> None:
        self.taken.append(footprint(stand, size))

    def place(self, stand: Stand, size) -> bool:
        """Take the ground if it is free. The two halves are never separated."""
        if not self.fits(stand, size):
            return False
        self.take(stand, size)
        return True
