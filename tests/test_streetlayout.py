"""Street furniture that is parallel to the street, because it was laid along it.

The failure these guard against does not look like a bug. Props sampled from a
grid and turned toward the nearest road are all *somewhere sensible* and all at
slightly different angles, and a boundary fence placed as a set of objects is a
line of panels with daylight between them. Both read instantly as generated.
"""

from __future__ import annotations

import math

import numpy as np

from city_builder.streetlayout import (
    Occupancy,
    Stand,
    bands_from_kerb,
    facing_for,
    footprint,
    headings,
    offset_line,
    resample,
    run_pieces,
    stations,
)


def straight(length=40.0, step=2.0, y=0.0):
    return np.stack([np.arange(0.0, length + step, step),
                     np.full(int(length / step) + 1, y)], axis=1)


def curve(radius=30.0, sweep=math.pi / 3, count=40):
    angles = np.linspace(0, sweep, count)
    return np.stack([radius * np.cos(angles), radius * np.sin(angles)], axis=1)


def test_everything_on_a_straight_street_faces_the_same_way():
    """Which is the whole point, and what facing-the-nearest-road did not give."""
    stands = stations(straight(), spacing=6.0)
    assert len(stands) > 3
    yaws = [s.yaw for s in stands]
    assert max(yaws) - min(yaws) < 1e-6


def test_props_on_a_curved_street_stay_parallel_to_it():
    """Parallel means turning with the street, not all pointing one way."""
    line = curve()
    stands = stations(line, spacing=8.0)
    for stand in stands:
        # The nearest bit of kerb, and the direction it runs.
        index = int(np.argmin(np.linalg.norm(line - np.array(stand.at), axis=1)))
        along = headings(line)[index]
        across = math.atan2(along[1], along[0]) + math.pi / 2
        assert abs(math.atan2(math.sin(stand.yaw - across),
                              math.cos(stand.yaw - across))) < 0.2


def test_a_band_is_the_kerb_line_moved_sideways():
    kerb = straight()
    bands = bands_from_kerb(kerb, furnishing=0.9, walking=1.5, plot=2.0)
    for name, expected in (("furnishing", 0.45), ("plot", 3.4), ("boundary", 4.4)):
        assert np.allclose(bands[name][:, 1], expected, atol=1e-6), name
    # And they are all still parallel to the kerb.
    for line in bands.values():
        assert np.allclose(np.diff(line[:, 1]), 0.0, atol=1e-6)


def test_the_walking_band_is_not_a_band_anything_stands_in():
    """It is between the furnishing strip and the plot, and has no line."""
    bands = bands_from_kerb(straight(), furnishing=0.9, walking=1.5, plot=2.0)
    assert set(bands) == {"furnishing", "plot", "boundary"}


def test_a_fence_covers_its_boundary_without_gaps():
    line = straight(length=20.0)
    pieces = run_pieces(line, piece=2.1)
    gaps = np.diff([p.along for p in pieces])
    assert len(pieces) >= 8
    assert np.allclose(gaps, 2.1, atol=1e-6)      # end to end, evenly
    assert max(p.yaw for p in pieces) - min(p.yaw for p in pieces) < 1e-6


def test_a_run_is_never_jittered():
    """A hedge with one panel nudged out of line is a hedge nobody built."""
    line = straight()
    twice = [run_pieces(line, piece=2.0), run_pieces(line, piece=2.0)]
    assert [p.at for p in twice[0]] == [p.at for p in twice[1]]


def test_jitter_moves_a_prop_along_the_street_and_not_across_it():
    """Sideways jitter is what made the first attempt look scattered."""
    line = straight(y=3.0)
    stands = stations(line, spacing=7.0, jitter=1.5, seed=4)
    assert all(abs(s.y - 3.0) < 1e-9 for s in stands)
    plain = stations(line, spacing=7.0, jitter=0.0)
    assert [s.along for s in stands] != [s.along for s in plain]


def test_resampling_keeps_the_line_where_it_was():
    line = curve()
    dense = resample(line, step=0.4)
    assert len(dense) > len(line)
    for point in dense[::7]:
        assert np.min(np.linalg.norm(line - point, axis=1)) < 0.6


def test_an_offset_can_go_either_side():
    line = straight()
    assert np.allclose(offset_line(line, 2.0, inward=1)[:, 1], 2.0)
    assert np.allclose(offset_line(line, 2.0, inward=-1)[:, 1], -2.0)


def test_two_props_are_not_put_in_the_same_place():
    ground = Occupancy()
    size = (1.0, 1.0, 1.0)
    first = [s for s in stations(straight(), spacing=3.0) if ground.place(s, size)]
    second = [s for s in stations(straight(), spacing=3.0) if ground.place(s, size)]
    assert first and not second


def test_nothing_is_placed_over_the_carriageway():
    """Not a cosmetic fault: it is an obstacle in a lane the map says is clear.

    The check is in the placing rather than in a report afterwards, because a
    report is something somebody has to read.
    """
    from shapely.geometry import Point, Polygon

    road = Polygon([(-5, -4), (45, -4), (45, 0), (-5, 0)])
    ground = Occupancy(forbidden=road)
    # Its centre is on the pavement and a corner of it is not: a bicycle 0.55 m
    # deep standing 0.2 m off the kerb reaches 7 cm into the lane. A test on the
    # centre point passes it; the footprint is what knows.
    over = Stand(10.0, 0.2, math.pi / 2, 10.0)
    assert road.covers(Point(over.x, over.y)) is False
    assert not ground.place(over, (1.75, 0.55, 1.05))
    clear = Stand(10.0, 2.0, math.pi / 2, 10.0)
    assert ground.place(clear, (1.75, 0.55, 1.05))


def test_a_footprint_is_the_rectangle_and_not_a_circle_around_it():
    """A long thing turned along the kerb takes a strip, not a disc."""
    long_ways = footprint(Stand(0.0, 0.0, 0.0, 0.0), (1.75, 0.55, 1.0))
    bounds = long_ways.bounds
    assert abs((bounds[3] - bounds[1]) - 1.75) < 1e-6      # across the street
    assert abs((bounds[2] - bounds[0]) - 0.55) < 1e-6      # into it


def test_a_footprint_turns_with_the_prop():
    turned = footprint(Stand(0.0, 0.0, math.pi / 2, 0.0), (1.75, 0.55, 1.0))
    bounds = turned.bounds
    assert abs((bounds[2] - bounds[0]) - 1.75) < 1e-6
    assert abs((bounds[3] - bounds[1]) - 0.55) < 1e-6


def test_asking_and_taking_are_never_separated():
    """`place` is the only way in, so a caller cannot check and forget to mark."""
    ground = Occupancy()
    stand = Stand(0.0, 0.0, 0.0, 0.0)
    assert ground.place(stand, (1.0, 1.0, 1.0))
    assert not ground.fits(stand, (1.0, 1.0, 1.0))


def test_a_prop_on_the_pavement_looks_at_the_road_not_away_from_it():
    """The front of a vending machine is the side with the drinks in it.

    `inward` points from the kerb toward the pavement, so a prop standing there
    turns the other way to face the street. Backwards, every machine and every
    cabinet stands with its back to the road — which is what the first render
    showed and no plan view would have caught.
    """
    kerb = straight()                       # runs +x, pavement on the +y side
    stands = stations(kerb, spacing=8.0, facing=facing_for(1))
    for stand in stands:
        # Looking at the road means looking toward -y.
        assert math.sin(stand.yaw) < -0.9


def test_the_convention_flips_with_the_side_of_the_street():
    assert facing_for(1) == "right"
    assert facing_for(-1) == "left"
    kerb = straight()
    right_side = stations(kerb, spacing=8.0, facing=facing_for(-1))
    assert all(math.sin(s.yaw) > 0.9 for s in right_side)
