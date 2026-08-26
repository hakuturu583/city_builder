"""Placing a reconstruction without putting a wall in the road.

The failures these guard against are all silent. A building that overhangs its
plot renders perfectly well from the far side; a splat cloud whose gaussians
were moved but not turned looks like a building in a thumbnail and like a
thicket of needles up close. Neither raises anything.
"""

from __future__ import annotations

import math

import numpy as np
from shapely.geometry import Polygon

from city_builder.fitting import overhang
from city_builder.splats import largest_that_fits, seat_inside, turn_and_scale


def cloud(width: float, depth: float, height: float, n: int = 400) -> np.ndarray:
    """Points filling a box, the way a reconstruction fills its own frame."""
    rng = np.random.default_rng(0)
    return rng.uniform([-width / 2, -depth / 2, 0.0],
                       [width / 2, depth / 2, height], size=(n, 3))


def plot(width: float, depth: float, centre=(10.0, 20.0)) -> list[tuple[float, float]]:
    x, y = centre
    return [(x - width / 2, y - depth / 2), (x + width / 2, y - depth / 2),
            (x + width / 2, y + depth / 2), (x - width / 2, y + depth / 2)]


def splats(n: int = 8) -> dict[str, np.ndarray]:
    """A minimal splat record: positions, sizes as logs, identity rotations."""
    rng = np.random.default_rng(1)
    fields = {"x": rng.uniform(-1, 1, n), "y": rng.uniform(-1, 1, n),
              "z": rng.uniform(0, 2, n)}
    for name in ("nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity"):
        fields[name] = np.zeros(n)
    for name in ("scale_0", "scale_1", "scale_2"):
        fields[name] = np.full(n, math.log(0.05))
    fields["rot_0"] = np.ones(n)
    for name in ("rot_1", "rot_2", "rot_3"):
        fields[name] = np.zeros(n)
    return fields


def test_a_building_that_overhangs_its_plot_is_shrunk_until_it_does_not():
    footprint = plot(20.0, 20.0)
    # Two metres too big in both directions, and centred on the plot, so it
    # spills evenly over all four sides.
    points = cloud(24.0, 24.0, 12.0) + np.array([10.0, 20.0, 0.0])
    before = overhang(points, Polygon(footprint))
    assert before["worst_overhang_m"] > 1.0

    seated, note = seat_inside(points, footprint)
    after = overhang(seated, Polygon(footprint))
    assert after["worst_overhang_m"] <= 0.05
    assert not note["gave_up"]
    assert note["shrunk_m"] > 0


def test_a_building_already_inside_its_plot_is_left_alone():
    footprint = plot(20.0, 20.0)
    points = cloud(16.0, 16.0, 12.0) + np.array([10.0, 20.0, 0.0])
    seated, note = seat_inside(points, footprint)
    assert note["scale"] == [1.0, 1.0]
    assert np.allclose(seated, points)


def test_the_wrong_axis_is_the_one_that_gives():
    """A reconstruction is usually wrong in one direction, not both.

    Shrinking uniformly to fix the wide axis takes the same fraction off a
    depth that was already short, which is how a building ends up standing in
    the middle of its plot with a gap all round. Within the stretch budget the
    two axes move by different amounts.
    """
    footprint = plot(8.0, 30.0)
    points = cloud(10.0, 26.0, 12.0) + np.array([10.0, 20.0, 0.0])   # too wide, short
    _, note = seat_inside(points, footprint)
    across, along = note["scale"]
    assert across < along


def test_it_shrinks_and_never_grows():
    footprint = plot(40.0, 40.0)
    points = cloud(10.0, 10.0, 8.0) + np.array([10.0, 20.0, 0.0])
    _, note = seat_inside(points, footprint)
    assert max(note["scale"]) <= 1.0


def test_a_reconstruction_of_the_wrong_building_says_so():
    footprint = plot(6.0, 6.0)
    points = cloud(40.0, 40.0, 20.0) + np.array([10.0, 20.0, 0.0])
    _, note = seat_inside(points, footprint)
    assert note["gave_up"]


def test_turning_a_building_turns_every_splat_with_it():
    """Moving the positions and leaving the rotations is the bug to catch.

    It is what one model repository's own helper does, and the result renders
    as a thicket of needles: each splat keeps the orientation it had before the
    building turned. A quarter turn about Z is the quaternion (cos 45, 0, 0,
    sin 45), and composing it with an identity rotation has to leave exactly
    that behind.
    """
    turned = turn_and_scale(splats(), yaw=math.pi / 2, scale=1.0,
                            centre=(0.0, 0.0), target=(0.0, 0.0), base_z=0.0)
    root_half = math.sqrt(0.5)
    assert np.allclose(turned["rot_0"], root_half)
    assert np.allclose(turned["rot_3"], root_half)
    assert np.allclose(turned["rot_1"], 0.0)
    assert np.allclose(turned["rot_2"], 0.0)


def test_scaling_a_building_scales_every_splat_with_it():
    before = splats()
    turned = turn_and_scale(before, yaw=0.0, scale=8.0, centre=(0.0, 0.0),
                            target=(0.0, 0.0), base_z=0.0)
    # Sizes are stored as logs, so the check is on the metres they mean.
    assert np.allclose(np.exp(turned["scale_0"]), np.exp(before["scale_0"]) * 8.0)


def test_the_building_stands_on_the_plot_and_its_strays_go_under_it():
    """The underside is a percentile, not the lowest splat.

    A reconstruction carries a few splats below the building it made, and
    standing the cloud on one of them holds the whole thing off the ground —
    which reads immediately as a building floating over its plot. So the bulk
    lands on ``base_z`` and the strays are left to sink below it.
    """
    turned = turn_and_scale(splats(200), yaw=0.4, scale=3.0, centre=(0.0, 0.0),
                            target=(10.0, 20.0), base_z=5.0)
    assert abs(float(np.percentile(turned["z"], 0.5)) - 5.0) < 1e-6
    assert float(np.mean(turned["z"] < 5.0)) < 0.02      # only the strays
    assert abs(float(np.mean(turned["x"])) - 10.0) < 3.0


def test_the_long_side_of_the_cloud_finds_the_long_side_of_the_plot():
    # A cloud three times as long as it is wide, on a plot the same shape:
    # the best fit is the turn that lines them up, and it is much better than
    # the quarter turn that does not.
    points = cloud(4.0, 12.0, 8.0)
    answers = largest_that_fits(points, plot_width=5.0, plot_depth=15.0)
    best_scale, best_yaw = answers[0]
    assert best_scale > 1.0
    assert min(abs(best_yaw), abs(best_yaw - math.pi)) < math.radians(6)


def test_only_half_a_turn_is_searched():
    """The other half is the facing, and fit cannot choose it.

    Both halves put the same footprint on the plot, so a search that scores
    them by fit picks between them arbitrarily — which is how an invented back
    wall ends up facing the street. Whatever chooses has to look at the
    photograph, so this deliberately does not offer the choice.
    """
    answers = largest_that_fits(cloud(4.0, 12.0, 8.0), 5.0, 15.0, steps=36)
    assert all(0.0 <= yaw < math.pi for _, yaw in answers)


def blob(centre, width: float, depth: float, n: int = 800) -> np.ndarray:
    rng = np.random.default_rng(3)
    return rng.uniform([centre[0] - width / 2, centre[1] - depth / 2, 0.0],
                       [centre[0] + width / 2, centre[1] + depth / 2, 9.0],
                       size=(n, 3))


def test_two_buildings_side_by_side_are_clear_even_when_both_leave_their_plots():
    """The line is where a building *goes*, not a wall it may not cross.

    Measured over sixteen: a median of 0.60 m past the plot boundary, and no
    overlap with anything, because plots have room around them. Shrinking to
    the line took up to 14 % off buildings that were harming nothing.
    """
    from city_builder.splats import interference, plan_hull

    outlines = {"a": plan_hull(blob((0.0, 0.0), 18.0, 18.0)),
                "b": plan_hull(blob((25.0, 0.0), 18.0, 18.0))}
    assert interference(outlines)["clear"]


def test_two_buildings_in_each_other_are_not_clear():
    from city_builder.splats import interference, plan_hull

    outlines = {"a": plan_hull(blob((0.0, 0.0), 20.0, 20.0)),
                "b": plan_hull(blob((8.0, 0.0), 20.0, 20.0))}
    report = interference(outlines)
    assert not report["clear"]
    assert report["overlaps"][0][0] > 50


def test_a_building_in_the_road_is_named():
    from shapely.geometry import Polygon

    from city_builder.splats import interference, plan_hull

    carriageway = Polygon([(-40, 12), (40, 12), (40, 20), (-40, 20)])
    outlines = {"kerbside": plan_hull(blob((0.0, 0.0), 18.0, 18.0)),
                "in_the_road": plan_hull(blob((0.0, 14.0), 18.0, 18.0))}
    report = interference(outlines, carriageway)
    assert not report["clear"]
    assert report["intrusions"][0][1] == "in_the_road"


def test_the_outline_ignores_the_stray_splats_a_cloud_carries():
    from city_builder.splats import plan_hull

    core = blob((0.0, 0.0), 10.0, 10.0)
    with_stray = np.vstack([core, [[300.0, 300.0, 5.0]]])
    assert plan_hull(with_stray).area < plan_hull(core).area * 1.6
