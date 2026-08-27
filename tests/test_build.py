

def test_a_kerb_between_a_road_and_a_pavement_survives():
    """The step a kerb exists to be is not a reason to delete it.

    The filter's job is to drop a border with carriageway on *both* sides — a
    lane divider stood up 15 cm is a wall down the middle of a road. Testing
    only for "paved on both sides" caught every real kerb the moment walkways
    were switched on: `Curbs: 0`, 394 vertices dropped, and a pavement meeting
    its road at a 3 cm lip.
    """
    from city_builder.build import clip_curbs
    from city_builder.geometry import Ribbon

    def strip(y0, y1, x0=-20.0, x1=20.0):
        return Ribbon(1, [(x0, y0, 0.0), (x1, y0, 0.0)], [(x0, y1, 0.0), (x1, y1, 0.0)], {})

    road = strip(-4.0, 0.0)
    pavement = strip(0.0, 3.0)
    kerb = Ribbon(9, [(-20.0, 0.0, 0.0), (20.0, 0.0, 0.0)],
                  [(-20.0, 0.0, 0.15), (20.0, 0.0, 0.15)], {})

    groups = {"Roads": [road], "Walkways": [pavement], "Curbs": [kerb]}
    clip_curbs(groups)
    assert groups["Curbs"], "the kerb between road and pavement was deleted"


def test_a_line_down_the_middle_of_a_road_is_still_dropped():
    """Which is what the filter was for."""
    from city_builder.build import clip_curbs
    from city_builder.geometry import Ribbon

    def strip(y0, y1, ident):
        return Ribbon(ident, [(-20.0, y0, 0.0), (20.0, y0, 0.0)],
                      [(-20.0, y1, 0.0), (20.0, y1, 0.0)], {})

    divider = Ribbon(9, [(-20.0, 0.0, 0.0), (20.0, 0.0, 0.0)],
                     [(-20.0, 0.0, 0.15), (20.0, 0.0, 0.15)], {})
    groups = {"Roads": [strip(-4.0, 0.0, 1), strip(0.0, 4.0, 2)],
              "Walkways": [], "Curbs": [divider]}
    clip_curbs(groups)
    assert not groups["Curbs"]
