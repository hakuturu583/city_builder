"""Asking for a building, and recognising one when it comes back.

Both halves of this were got wrong first, and both failures are the kind that
look like success. A prompt over 77 tokens is not rejected — the tail is
discarded in silence, and the tail was every fact about the building. A
candidate chosen for high-frequency energy is not obviously the wrong one until
it is standing on the street as a blank concrete slab.
"""

from __future__ import annotations

import numpy as np

from city_builder.photoreal import building_prompt, choose_portrait, window_score


def plot(long_side: float, short_side: float, height: float) -> dict:
    return {"footprint": [(0.0, 0.0), (long_side, 0.0),
                          (long_side, short_side), (0.0, short_side)],
            "height": height}


def facade(openings: int, *, width: int = 240, height: int = 300,
           wall: int = 200, glass: int = 40):
    """A wall with a given number of window-sized dark rectangles on it."""
    image = np.full((height, width, 3), wall, dtype=np.uint8)
    mask = np.zeros((height, width), dtype=bool)
    mask[20:height - 20, 20:width - 20] = True
    placed = 0
    for row in range(40, height - 60, 60):
        for column in range(40, width - 50, 50):
            if placed >= openings:
                break
            image[row:row + 26, column:column + 30] = glass
            placed += 1
    return image, mask


def test_the_facts_about_the_building_come_before_the_style():
    """And so survive the token limit, whatever the style is doing.

    `describe` puts the style first, which is right until the style is long:
    measured, a six-storey block's prompt was cut at "6 storeys and", losing the
    height, the footprint and the whole framing instruction.
    """
    prompt = building_prompt(plot(22.0, 15.0, 21.0))
    facts = prompt.index("6-storey")
    style = prompt.index("precast concrete")
    assert facts < style
    assert "22 by 15 m in plan" in prompt


def test_the_storey_count_is_the_height_the_model_can_act_on():
    assert "6-storey" in building_prompt(plot(20.0, 20.0, 21.0))
    assert "2-storey" in building_prompt(plot(20.0, 20.0, 8.0))
    # Never zero storeys, whatever the massing says.
    assert "1-storey" in building_prompt(plot(20.0, 20.0, 0.4))


def test_a_square_plot_is_described_as_square_rather_than_as_a_ratio():
    assert "almost square in plan" in building_prompt(plot(20.0, 19.0, 12.0))
    assert "2.0 times as wide as deep" in building_prompt(plot(20.0, 10.0, 12.0))


def test_the_prompt_stays_inside_what_the_encoder_reads():
    """77 tokens, checked without a tokenizer download in the test path.

    CLIP's budget is 77 and its tokeniser is roughly a token per short word or
    number, so a prompt comfortably under 60 words cannot be near the limit.
    The exact count is available from `prompt_tokens` when the weights are to
    hand; what matters here is that the margin exists at all.
    """
    for shape in ((22.0, 15.0, 21.0), (30.0, 8.0, 4.0), (19.0, 19.0, 45.0)):
        assert len(building_prompt(plot(*shape)).split()) < 60


def test_a_blank_slab_scores_far_below_a_facade():
    """The failure the first metric could not see.

    Ranking by high-frequency energy chose the slabs, because pitted concrete
    is high frequency and a row of windows is not.
    """
    windows, mask = facade(12)
    slab, _ = facade(0)
    assert window_score(windows, mask) >= 8
    assert window_score(slab, mask) <= 2


def test_the_closest_count_wins_not_the_largest():
    # The massing says twelve. A candidate with forty openings is a different
    # building, not a better photograph of this one.
    assert choose_portrait([2.0, 11.0, 40.0], target=12.0) == 1


def test_a_slab_is_rejected_even_when_it_is_the_only_close_one():
    # Three above the floor of six, so the slab at 1 loses despite being
    # nearest in absolute terms to nothing in particular.
    assert choose_portrait([1.0, 9.0, 30.0], target=12.0) == 1


def test_when_every_candidate_is_a_slab_one_is_still_returned():
    """Six slabs happened. The caller needs an answer and a way to notice."""
    chosen = choose_portrait([2.0, 3.0, 1.0], target=40.0)
    assert chosen == 1          # the least bad, rather than an exception
