"""Decorating a reconstruction without letting it wander off its plot.

The measurement this module exists to protect is that the enhancement survives
being averaged over views. What can be tested without a diffusion model is the
frame it happens in: an orbit that actually orbits the object, a camera in the
convention the renderer reads, and a detail measure that answers the one
question it is asked.
"""

from __future__ import annotations

import numpy as np

from city_builder.enhance import ENHANCE_STRENGTH, PROMPTS, orbit_cameras, surface_detail
from city_builder.splats import look_at_opencv


def noisy(width: int = 64, amplitude: int = 60) -> np.ndarray:
    rng = np.random.default_rng(0)
    base = np.full((width, width, 3), 128, dtype=np.int16)
    return np.clip(base + rng.integers(-amplitude, amplitude, base.shape),
                   0, 255).astype(np.uint8)


def test_the_camera_looks_where_it_was_pointed():
    view = look_at_opencv([5.0, 0.0, 2.0], [0.0, 0.0, 2.0])
    # A point at the target must land in front of the camera: +z forward.
    ahead = view @ np.array([0.0, 0.0, 2.0, 1.0])
    assert ahead[2] > 0
    assert abs(float(np.linalg.norm(ahead[:3])) - 5.0) < 1e-4


def test_the_camera_is_not_the_other_convention():
    """OpenGL's -z forward is the mistake this replaces, and it is silent.

    Handed to gsplat it renders an empty frame — which reads as a broken
    pipeline rather than as a camera facing backwards.
    """
    view = look_at_opencv([0.0, -8.0, 1.0], [0.0, 0.0, 1.0])
    forward = np.linalg.inv(view)[:3, 2]        # the camera's own +z, in world
    assert float(np.dot(forward, np.array([0.0, 1.0, 0.0]))) > 0.9


def test_the_orbit_goes_all_the_way_round_the_object():
    cloud = np.random.default_rng(1).uniform([-5, -5, 0], [5, 5, 12], size=(500, 3))
    cameras = orbit_cameras(cloud, 8)
    eyes = np.array([np.linalg.inv(v)[:3, 3] for v in cameras])
    centre = eyes.mean(axis=0)
    angles = np.sort(np.arctan2(eyes[:, 1] - centre[1], eyes[:, 0] - centre[0]))
    # Eight evenly spread bearings, and none of them inside the building.
    assert np.allclose(np.diff(angles), np.diff(angles)[0], atol=0.2)
    assert (np.linalg.norm(eyes[:, :2], axis=1) > 5.0).all()


def test_a_stray_splat_does_not_push_the_orbit_into_the_next_county():
    """Percentiles frame the shot, so one outlier cannot shrink the subject."""
    cloud = np.random.default_rng(2).uniform([-5, -5, 0], [5, 5, 12], size=(500, 3))
    with_stray = np.vstack([cloud, [[900.0, 900.0, 900.0]]])
    near = orbit_cameras(cloud, 4)
    far = orbit_cameras(with_stray, 4)
    reach = lambda cams: float(np.mean([np.linalg.norm(np.linalg.inv(v)[:3, 3])
                                        for v in cams]))
    assert reach(far) < reach(near) * 1.5


def test_detail_rises_with_texture_and_ignores_the_backdrop():
    flat = np.full((64, 64, 3), 128, dtype=np.uint8)
    # A flat field has no colour variation, so nothing counts as on-object and
    # the answer is zero rather than a number about the background.
    assert surface_detail(flat) == 0.0
    assert surface_detail(noisy()) > surface_detail(noisy(amplitude=8))


def test_each_kind_of_street_furniture_is_asked_for_itself():
    """A facade prompt over a canopy finds windows in it. Measured elsewhere;
    guarded here so the prompts cannot quietly collapse into one."""
    assert set(PROMPTS) == {"building", "tree", "pole"}
    assert "windows" in PROMPTS["building"]
    assert "windows" not in PROMPTS["tree"]
    assert "leaves" in PROMPTS["tree"]
    assert "insulators" in PROMPTS["pole"]


def test_the_strength_stays_in_the_range_that_survives_a_bake():
    # Above roughly 0.4 the model proposes a different building, and different
    # buildings do not agree between views: 2.49 -> 2.16 when that was tried.
    assert 0.15 <= ENHANCE_STRENGTH <= 0.35
