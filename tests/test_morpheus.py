"""Handing cameras to another package's conventions without silently flipping them.

Nothing here needs Morpheus installed, and that is the point: the conversions
are where the mistakes live. A pose written in the wrong handedness produces a
stylised trajectory that looks plausible frame by frame and walks backwards
through the scene, which nothing downstream checks.
"""

from __future__ import annotations

import json
import math

import numpy as np

from city_builder.morpheus import (
    GL_TO_CV,
    camera_path,
    dataparser_transform,
    export_views,
)


def looking_at(eye, target) -> np.ndarray:
    """A world-to-camera matrix in this package's convention: +z forward, y down."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    forward = target - eye
    forward /= np.linalg.norm(forward)
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    cam_to_world = np.eye(4)
    cam_to_world[:3, :3] = np.stack([right, down, forward], axis=1)
    cam_to_world[:3, 3] = eye
    return np.linalg.inv(cam_to_world)


def test_the_camera_comes_back_where_it_started():
    """Morpheus undoes what this writes, so the round trip has to be identity.

    It reads a pose as OpenGL camera-to-world and multiplies by `gl_to_cv` to
    get OpenCV. Applying that to what we wrote must return the OpenCV pose we
    started from, or every frame is stylised from a camera somewhere else.
    """
    view = looking_at([3.0, -4.0, 1.6], [0.0, 0.0, 2.0])
    written = camera_path([view], width=512, height=512, focal=400.0)
    stored = np.asarray(written["camera_path"][0]["camera_to_world"]).reshape(4, 4)

    recovered_cam_to_world = stored @ GL_TO_CV
    assert np.allclose(np.linalg.inv(recovered_cam_to_world), view, atol=1e-9)


def test_the_camera_still_faces_the_thing_it_was_pointed_at():
    """The same property said in the open, because a handedness bug survives
    a round trip that undoes itself with the same wrong matrix twice."""
    eye, target = np.array([6.0, 0.0, 2.0]), np.array([0.0, 0.0, 2.0])
    written = camera_path([looking_at(eye, target)], width=256, height=256, focal=200.0)
    stored = np.asarray(written["camera_path"][0]["camera_to_world"]).reshape(4, 4)

    gaze = -stored[:3, 2]           # an OpenGL camera looks down its own -z
    assert float(np.dot(gaze, target - eye)) > 0
    assert np.allclose(stored[:3, 3], eye)


def test_the_field_of_view_is_the_one_morpheus_will_reconstruct():
    """It writes a fov and rebuilds a focal length from it, through the height."""
    height, focal = 512, 400.0
    written = camera_path([looking_at([1, 1, 1], [0, 0, 0])],
                          width=height, height=height, focal=focal)
    fov = math.radians(written["camera_path"][0]["fov"])
    assert abs(height / (2 * math.tan(fov / 2)) - focal) < 1e-6


def test_the_transform_is_the_identity_because_nothing_was_trained():
    record = dataparser_transform()
    assert record["scale"] == 1.0
    assert np.allclose(np.asarray(record["transform"]), np.eye(4)[:3])


def test_frames_and_depths_are_written_in_step(tmp_path):
    rgb = [np.full((32, 32, 3), i, np.uint8) for i in range(3)]
    depth = [np.full((32, 32), 5.0 + i, np.float32) for i in range(3)]
    views = [looking_at([3.0 + i, 0.0, 2.0], [0.0, 0.0, 2.0]) for i in range(3)]

    paths = export_views(rgb, depth, views, str(tmp_path), focal=30.0)

    for index in range(3):
        assert (tmp_path / "renders" / f"{index:05d}_rgb.png").exists()
        loaded = np.load(tmp_path / "renders" / f"{index:05d}_depth.npy")
        # Paired by index, so a depth that drifted would stylise the wrong view.
        assert loaded[0, 0] == 5.0 + index
    with open(paths["camera_path"]) as handle:
        assert len(json.load(handle)["camera_path"]) == 3


def test_a_missing_depth_is_refused_rather_than_shortening_the_trajectory():
    rgb = [np.zeros((8, 8, 3), np.uint8)] * 3
    views = [np.eye(4)] * 3
    try:
        export_views(rgb, [np.zeros((8, 8), np.float32)] * 2, views, "/tmp", focal=8.0)
    except ValueError as error:
        assert "3 frames, 2 depths" in str(error)
    else:                                       # pragma: no cover - the bug case
        raise AssertionError("a short depth list was accepted")
