"""The catalogue of things on a pavement, as something a person can edit.

What is being guarded here is mostly that a mistake in the file is *loud*. A
prop with a typo'd setting, a negative count or a frame nobody implements has
to fail at load, because the alternative is a run that succeeds and a street
that is quietly wrong.
"""

from __future__ import annotations

import pytest

from city_builder.streetprops import (
    DEFAULT_CATALOGUE,
    FRAMES,
    PLACES,
    Catalogue,
    Prop,
)


def a_prop(**over) -> Prop:
    settings = {"name": "bin", "size": (0.6, 0.6, 0.95),
                "prompt": "photograph of a bin", "shape": "cylinder",
                "frame": "tall", "against": "furnishing", "count": 2}
    settings.update(over)
    return Prop(**settings)


def test_a_catalogue_survives_being_written_out_and_read_back(tmp_path):
    path = DEFAULT_CATALOGUE.write_yaml(str(tmp_path / "props.yaml"))
    again = Catalogue.from_yaml(path)
    assert len(again) == len(DEFAULT_CATALOGUE)
    assert again.total == DEFAULT_CATALOGUE.total
    for original in DEFAULT_CATALOGUE:
        copy = again[original.name]
        assert copy.size == original.size
        assert copy.against == original.against
        assert copy.frame == original.frame
        assert copy.count == original.count


def test_a_typo_in_the_file_is_an_error_not_a_shrug():
    """The worst outcome is a setting that silently does nothing."""
    with pytest.raises(ValueError, match="unknown setting"):
        Catalogue.from_dict({"bin": {"size": [1, 1, 1], "prompt": "a bin",
                                     "quantity": 3}})


def test_the_things_a_prop_cannot_be():
    with pytest.raises(ValueError, match="three positive metres"):
        a_prop(size=(0.6, 0.0, 0.9))
    with pytest.raises(ValueError, match="shape"):
        a_prop(shape="blob")
    with pytest.raises(ValueError, match="frame"):
        a_prop(frame="letterbox")
    with pytest.raises(ValueError, match="against"):
        a_prop(against="roof")
    with pytest.raises(ValueError, match="count"):
        a_prop(count=-1)
    with pytest.raises(ValueError, match="needs a prompt"):
        a_prop(prompt="   ")


def test_anything_upright_is_photographed_in_an_upright_frame():
    """A slim thing in a square frame comes back as something else.

    Measured: a 16 cm bollard shot square returned a yellow fingerpost sign,
    and a vending machine a plain red box. The reconstruction crops to the
    subject and squares it up, so a portrait frame is what puts pixels on a
    tall object in the first place.
    """
    for prop in DEFAULT_CATALOGUE:
        across, deep, tall = prop.size
        widest = max(across, deep)
        if tall > 1.3 * widest:
            assert prop.frame == "tall", prop.name
        elif widest > 1.6 * tall:
            # Long and low: a bench, a hedge, a wheel stop. Anything nearer to
            # cubic than this has no long axis worth framing on.
            assert prop.frame == "wide", prop.name


def test_nothing_appears_often_enough_to_read_as_a_rule():
    """Five utility cabinets in a row is not a density any street has.

    That was the first catalogue, and the giveaway. Nothing is common enough
    here to be noticed as a repetition, and the things that exist once in a
    place — a postbox, a convex mirror — appear once or twice.
    """
    for prop in DEFAULT_CATALOGUE:
        assert prop.count <= 8, prop.name
    assert DEFAULT_CATALOGUE["cabinet"].count == 1
    assert DEFAULT_CATALOGUE["postbox"].count == 1
    assert DEFAULT_CATALOGUE["mirror"].count <= 2


def test_every_place_a_prop_can_stand_has_something_standing_there():
    for place in PLACES:
        assert DEFAULT_CATALOGUE.at(place), place


def test_nothing_bulky_is_asked_to_stand_on_the_footway():
    """A pavement is for walking down, and a vending machine in it is not.

    Placed by "somewhere on the pavement", twenty-seven props left a 2.4 m
    footway with a bicycle and an A-board across the middle. Anything with a
    metre of footprint belongs on the plot behind the kerb line, which is where
    it is in life: a machine, a bicycle and a stack of crates all stand on
    private ground with their backs to a wall.
    """
    for prop in DEFAULT_CATALOGUE.at("furnishing"):
        assert prop.radius <= 0.5, f"{prop.name} is too wide for the kerb strip"


def test_the_walking_band_is_wide_enough_to_walk_down():
    from city_builder.streetprops import FURNISHING_WIDTH, WALKING_WIDTH

    assert WALKING_WIDTH >= 1.2          # two people, or one with a pushchair
    assert FURNISHING_WIDTH <= 1.0       # a bin's width, not a machine's


def test_the_catalogue_can_be_replaced_wholesale(tmp_path):
    """A suburb and a city centre differ in this list and nothing else here."""
    path = tmp_path / "quiet.yaml"
    path.write_text(
        "postbox:\n"
        "  size: [0.55, 0.45, 1.35]\n"
        "  prompt: photograph of a red postbox\n"
        "  against: furnishing\n"
        "  count: 1\n")
    quiet = Catalogue.from_yaml(str(path))
    assert quiet.total == 1
    assert quiet["postbox"].frame in FRAMES


def test_a_prop_knows_what_to_keep_clear_around_it():
    assert a_prop(size=(1.75, 0.55, 1.05)).radius == pytest.approx(0.875)
    assert a_prop(size=(0.6, 0.6, 0.95)).tall == pytest.approx(0.95)


def test_nothing_in_the_catalogue_tells_a_driver_what_to_do():
    """Traffic rules belong to the map, and a generated one can contradict it.

    A no-entry plate invented on a street the map routes traffic down does not
    make the scene prettier — it makes the scenario wrong, and everything
    downstream reads the map as the truth. A convex mirror is fine: it is an
    aid to seeing, not an instruction.
    """
    regulatory = ("road sign", "traffic sign", "traffic light", "traffic signal",
                  "stop sign", "speed limit", "no entry", "no parking",
                  "lane arrow", "give way", "yield sign")
    for prop in DEFAULT_CATALOGUE:
        lowered = f"{prop.name} {prop.prompt}".lower()
        for phrase in regulatory:
            assert phrase not in lowered, f"{prop.name} mentions {phrase!r}"


def test_the_mirror_is_still_allowed():
    """The rule is about instructions, not about anything on a pole."""
    assert DEFAULT_CATALOGUE["mirror"].count >= 1
