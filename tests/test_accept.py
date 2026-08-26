"""Catching a reconstruction that is not the thing it was asked for.

The numbers in these tests are the five props the thresholds were calibrated
on — three that were right and two that were wrong — so a change that moves a
threshold has to move past a real measurement rather than past a guess.
"""

from __future__ import annotations

import numpy as np

from city_builder.accept import (
    DETAIL_FLOOR,
    PROPORTION_CEILING,
    cropped_detail,
    detail_kept,
    proportion_error,
    verdict,
)

#: What the five actually measured. Kept here because the thresholds mean
#: nothing without them.
MEASURED = {
    #            proportion  detail kept  was it right
    "bin":       (1.34, 1.04, True),
    "planter":   (1.44, 0.76, True),
    "cabinet":   (1.79, 0.73, True),
    "vending":   (1.25, 0.31, False),
    "bollard":   (5.62, 0.43, False),
}


def textured(width=120, height=160, amplitude=70, seed=0):
    rng = np.random.default_rng(seed)
    frame = np.clip(np.full((height, width, 3), 120, np.int16)
                    + rng.integers(-amplitude, amplitude, (height, width, 3)), 0, 255)
    mask = np.zeros((height, width), bool)
    mask[10:height - 10, 10:width - 10] = True
    return frame.astype(np.uint8), mask


def test_the_thresholds_agree_with_every_prop_that_was_judged_by_eye():
    """Five props, three good and two bad, and no argument about which."""
    for name, (proportion, kept, was_right) in MEASURED.items():
        accepted = proportion <= PROPORTION_CEILING and kept >= DETAIL_FLOOR
        assert accepted == was_right, name


def test_neither_gate_would_have_done_it_alone():
    """Which is why there are two.

    Proportion says the vending machine is the best of the five and it is one
    of the wrong ones; detail says nothing special about the bollard's shape.
    """
    by_proportion = {n: p <= PROPORTION_CEILING for n, (p, _, _) in MEASURED.items()}
    by_detail = {n: k >= DETAIL_FLOOR for n, (_, k, _) in MEASURED.items()}
    assert by_proportion["vending"] and not MEASURED["vending"][2]
    assert by_detail["bollard"] is False and by_proportion["bollard"] is False
    # Proportion alone would pass the vending machine; detail alone catches both,
    # but only because the bollard also lost its surface — a signpost that kept
    # one would walk straight through.
    assert sum(by_proportion.values()) == 4
    assert sum(by_detail.values()) == 3


def test_a_pole_reconstructed_as_a_signpost_is_out_of_proportion():
    # 0.16 x 0.16 x 0.9 asked for; 0.29 x 0.98 x 0.98 returned.
    assert proportion_error([0.29, 0.98, 0.98], [0.16, 0.16, 0.9]) > PROPORTION_CEILING


def test_a_prop_that_came_back_lying_down_is_not_penalised_for_it():
    """Pairing is by length, so an object on its side is the same object.

    Which way up a reconstruction arrives is a separate problem, solved when it
    is placed; it is not evidence that the wrong thing was made.
    """
    upright = proportion_error([0.7, 0.45, 1.45], [0.7, 0.45, 1.45])
    on_its_side = proportion_error([1.45, 0.45, 0.7], [0.7, 0.45, 1.45])
    assert abs(upright - 1.0) < 1e-9
    assert abs(on_its_side - 1.0) < 1e-9


def test_detail_is_measured_on_the_crop_not_the_frame():
    """A subject further away is not a subject with less surface on it."""
    frame, mask = textured()
    small = np.full((400, 400, 3), 150, np.uint8)
    small_mask = np.zeros((400, 400), bool)
    small[100:260, 100:220] = frame
    small_mask[110:250, 110:210] = True
    close = cropped_detail(frame, mask)
    far = cropped_detail(small, small_mask)
    assert abs(close - far) / max(close, 1e-6) < 0.35


def test_the_best_view_is_the_one_that_counts():
    """A reconstruction may have a plain back; it was only ever shown a front."""
    reference, mask = textured(seed=1)
    flat = (np.full_like(reference, 130), mask)
    good = (reference, mask)
    assert detail_kept(reference, mask, [flat, flat, good]) > 0.9
    assert detail_kept(reference, mask, [flat, flat, flat]) < DETAIL_FLOOR


def test_the_verdict_says_which_way_it_failed():
    reference, mask = textured(seed=2)
    flat = [(np.full_like(reference, 130), mask)]
    said = verdict(reference, mask, flat, extent=[1.0, 1.0, 0.3], size=[0.16, 0.16, 0.9])
    assert not said["accepted"]
    assert "different shape" in said["because"]
    assert "without the surface" in said["because"]
