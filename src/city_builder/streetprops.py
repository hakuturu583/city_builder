"""What stands on the pavement, as a file somebody can edit.

The poles and trees in :mod:`city_builder.furniture` are built from primitives
because the map knows where they go. Everything else on a street — a vending
machine, a sign, a bicycle against a wall — is not in any map, and is made the
same way the buildings are: a crude massing, a photograph of it, a
reconstruction of that.

Which means the catalogue is a set of *decisions*, not geometry: what belongs
on this kind of street, how big it is, how many of it, and what to ask an image
model for. Those belong in a file beside the map, for the same reason the rest
of the configuration does — a street in a suburb and a street in a city centre
differ in this list and in nothing else here.

**Nothing here may carry a traffic rule.** A sign that says what a driver must
do belongs to the map, and a generated one can contradict it: a no-entry plate
invented on a street the map routes traffic down does not make the scene
prettier, it makes the scenario wrong, and every consumer of this scene reads
the map as the truth. So road signs, signals, lane arrows and painted
regulatory markings are out of the catalogue by rule rather than by omission.
What is allowed is the furniture that carries no instruction — a convex mirror
is an aid to seeing, not an order.

Two more entries are load-bearing and were learned the hard way.

**``frame``** is the shape of picture to take. An upright thing photographed in
a square frame is mostly background, and a reconstruction crops to the subject
and squares it up again, so a slim object arrives with very little of itself in
the picture: a 16 cm bollard came back as a yellow fingerpost sign and a vending
machine as a plain red box. Anything tall gets a portrait frame.

**Only what stands on the ground.** An air-conditioning unit and an electricity
meter hang on a building, and the buildings here already carry theirs — putting
one on the pavement is the same category error as inventing a road sign, just a
quieter one. This catalogue is the things a pavement has *standing on it*.

**``count``** is per junction and small on purpose. The first catalogue put five
utility cabinets in a row on one pavement, which is not a density any street
has; density was what made it read as a rule rather than as a place.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any

#: Where a prop belongs, as the three bands a pavement is really made of.
#:
#: ``furnishing`` is the strip along the kerb that street furniture has always
#: occupied — a bin, a postbox, a mirror on a pole. ``walking`` is the rest of
#: the footway and is not a place: it is what the pavement is *for*, and a
#: vending machine standing in it is a pavement nobody can walk down.
#: ``plot`` is the land between the footway and the building, which is where
#: the bulky things actually live — a machine, a bicycle, a stack of crates
#: are all on private ground with their backs to a wall.
#:
#: Getting this wrong is not a small thing. Placed by "somewhere on the
#: pavement", twenty-seven props left a 2.4 m footway with a bicycle and an
#: A-board across the middle of it.
PLACES = ("furnishing", "plot", "boundary")

#: How much footway to leave clear, in metres. Anything that would narrow the
#: walking band below this is not placed at all.
WALKING_WIDTH = 1.5

#: How wide the furnishing strip is, measured from the kerb.
FURNISHING_WIDTH = 0.9

#: Picture shapes, as (width, height). See the module docstring for why this
#: matters more than it looks like it should.
FRAMES: dict[str, tuple[int, int]] = {
    "tall": (768, 1152),
    "wide": (1152, 768),
    "square": (1024, 1024),
}

#: Massing primitives. A prop does not need a good one — the prompt carries the
#: object — but it does need the right silhouette and the right size.
SHAPES = ("box", "cylinder", "sign")

#: How a prop occupies a street. A ``point`` prop stands somewhere: a postbox,
#: a bicycle, a vending machine. A ``run`` is a *line* — a fence, a hedge, a
#: block wall — and is laid end to end along a boundary rather than scattered
#: along it. Placed as points they come out at angles to each other and to the
#: street, which no boundary treatment ever is: they are parallel because they
#: follow the same line the pavement does.
KINDS = ("point", "run")


@dataclass(frozen=True)
class Prop:
    """One kind of thing on the pavement."""

    name: str
    size: tuple[float, float, float]        # metres, (across, deep, tall)
    prompt: str
    shape: str = "box"
    frame: str = "tall"
    against: str = "plot"
    count: int = 1
    kind: str = "point"
    #: For a run, how much of its length to overlap the next piece, so a line
    #: of fence reads as one fence rather than as panels with gaps.
    overlap: float = 0.05

    def __post_init__(self) -> None:
        if len(self.size) != 3 or any(v <= 0 for v in self.size):
            raise ValueError(f"{self.name}: size must be three positive metres, "
                             f"got {self.size!r}")
        if self.shape not in SHAPES:
            raise ValueError(f"{self.name}: shape {self.shape!r} is not one of {SHAPES}")
        if self.frame not in FRAMES:
            raise ValueError(f"{self.name}: frame {self.frame!r} is not one of "
                             f"{tuple(FRAMES)}")
        if self.against not in PLACES:
            raise ValueError(f"{self.name}: against {self.against!r} is not one of {PLACES}")
        if self.kind not in KINDS:
            raise ValueError(f"{self.name}: kind {self.kind!r} is not one of {KINDS}")
        if self.count < 0:
            raise ValueError(f"{self.name}: count cannot be negative")
        if not 0.0 <= self.overlap < 0.5:
            raise ValueError(f"{self.name}: overlap must be a small fraction")
        if not self.prompt.strip():
            raise ValueError(f"{self.name}: needs a prompt; the massing is a box")

    @property
    def tall(self) -> float:
        return float(self.size[2])

    @property
    def length(self) -> float:
        """How much of a boundary one piece of a run covers."""
        return float(self.size[0] * (1.0 - self.overlap))

    @property
    def radius(self) -> float:
        """Half the footprint's larger side — what to keep clear around it."""
        return float(max(self.size[0], self.size[1]) / 2)


@dataclass(frozen=True)
class Catalogue:
    """The props for one kind of street, in the order they are placed."""

    props: tuple[Prop, ...] = ()

    def __iter__(self):
        return iter(self.props)

    def __len__(self) -> int:
        return len(self.props)

    def __getitem__(self, name: str) -> Prop:
        for prop in self.props:
            if prop.name == name:
                return prop
        raise KeyError(name)

    def at(self, place: str) -> tuple[Prop, ...]:
        return tuple(prop for prop in self.props if prop.against == place)

    @property
    def total(self) -> int:
        return sum(prop.count for prop in self.props)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Catalogue:
        """Build from a mapping of name to settings.

        Unknown keys are an error rather than a shrug, the same as the rest of
        the configuration: a typo that silently does nothing is the worst
        outcome, because the run succeeds and only the street is wrong.
        """
        known = {f.name for f in fields(Prop)} - {"name"}
        props = []
        for name, settings in (data or {}).items():
            settings = dict(settings or {})
            unknown = set(settings) - known
            if unknown:
                raise ValueError(f"{name}: unknown setting(s) {sorted(unknown)}; "
                                 f"expected {sorted(known)}")
            if "size" in settings:
                settings["size"] = tuple(float(v) for v in settings["size"])
            props.append(Prop(name=name, **settings))
        return cls(tuple(props))

    @classmethod
    def from_yaml(cls, path: str) -> Catalogue:
        import yaml

        with open(path) as handle:
            return cls.from_dict(yaml.safe_load(handle))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for prop in self.props:
            record = asdict(prop)
            record.pop("name")
            record["size"] = list(record["size"])
            out[prop.name] = record
        return out

    def write_yaml(self, path: str) -> str:
        import yaml

        with open(path, "w") as handle:
            yaml.safe_dump(self.to_dict(), handle, sort_keys=False,
                           default_flow_style=False, allow_unicode=True)
        return path


def _prop(name, size, prompt, **rest) -> Prop:
    return Prop(name=name, size=size, prompt=prompt, **rest)


#: A Japanese street, as a default worth arguing with. What is *not* here is as
#: considered as what is: the first attempt at this list was chosen for what
#: models easily, and produced five utility cabinets in a row on a pavement.
DEFAULT_CATALOGUE = Catalogue((
    _prop("vending", (1.10, 0.75, 1.90),
          "photograph of a Japanese drinks vending machine on a pavement, tall "
          "illuminated display of cans and bottles behind glass, coin slot, buttons "
          "and a change tray, white and red painted steel, overcast daylight, one "
          "machine alone, whole machine visible, plain background",
          frame="tall", against="plot", count=4),
    _prop("bicycle", (1.75, 0.55, 1.05),
          "photograph of a single Japanese city bicycle parked on a pavement, "
          "step-through frame, basket at the front, mudguards, kickstand down, worn "
          "paint, overcast daylight, one bicycle alone, whole bicycle visible, plain "
          "background",
          frame="wide", against="plot", count=6),
    _prop("aboard", (0.65, 0.55, 1.00),
          "photograph of an A-frame shop sign standing on a pavement, two hinged "
          "boards, handwritten menu on a black surface, scuffed metal frame, overcast "
          "daylight, one sign alone, whole sign visible, plain background",
          frame="tall", against="plot", count=3),
    _prop("fireext", (0.45, 0.30, 0.90),
          "photograph of a Japanese fire extinguisher box on a pavement, red painted "
          "steel cabinet on short legs, glass front panel, white lettering, rust "
          "spots, overcast daylight, one box alone, whole box visible, plain background",
          frame="tall", against="plot", count=2),
    _prop("bench", (1.60, 0.55, 0.80),
          "photograph of a public bench on a pavement, wooden slats on a painted steel "
          "frame, worn varnish, leaves caught underneath, overcast daylight, one bench "
          "alone, whole bench visible, plain background",
          frame="wide", against="plot", count=2),
    _prop("cone", (0.35, 0.35, 0.70),
          "photograph of an orange traffic cone standing on tarmac, moulded plastic "
          "with a reflective white band, scuffed and dusty, overcast daylight, one "
          "cone alone, whole cone visible, plain background",
          shape="cylinder", frame="tall", against="furnishing", count=4),
    _prop("scooter", (1.70, 0.60, 1.05),
          "photograph of a small Japanese scooter parked on a pavement, step-through "
          "body, front basket, single seat, side stand down, chipped paint, overcast "
          "daylight, one scooter alone, whole scooter visible, plain background",
          frame="wide", against="plot", count=3),
    _prop("pots", (0.90, 0.60, 0.65),
          "photograph of a group of potted plants outside a shop, several plastic and "
          "terracotta pots of different sizes on the pavement, green leaves, soil and "
          "water marks, overcast daylight, whole group visible, plain background",
          frame="wide", against="plot", count=5),
    _prop("crates", (0.90, 0.60, 1.00),
          "photograph of a stack of plastic beer crates outside a shop, coloured "
          "moulded crates stacked four high, scuffed and faded, overcast daylight, one "
          "stack alone, whole stack visible, plain background",
          frame="tall", against="plot", count=3),
    _prop("fence", (2.20, 0.10, 1.20),
          "photograph of a galvanised steel mesh fence panel with posts, diamond wire "
          "mesh, rust at the joints, weeds at the base, overcast daylight, one "
          "straight panel, whole panel visible, plain background",
          frame="wide", against="boundary", kind="run", count=6),
    _prop("hedge", (2.00, 0.70, 1.10),
          "photograph of a clipped garden hedge along a boundary, dense small green "
          "leaves, flat trimmed top and sides, bare woody stems at the base, overcast "
          "daylight, one straight length, whole hedge visible, plain background",
          frame="wide", against="boundary", kind="run", count=6),
    _prop("banner", (0.60, 0.15, 1.80),
          "photograph of a Japanese nobori banner flag outside a shop, tall narrow "
          "cloth banner on a pole in a weighted base, printed lettering, creased fabric, "
          "overcast daylight, one banner alone, whole banner visible, plain background",
          frame="tall", against="plot", count=4),
    _prop("carstop", (0.60, 0.20, 0.20),
          "photograph of a concrete wheel stop block on a car park surface, weathered "
          "grey concrete, chipped corners, bolt holes, overcast daylight, one block "
          "alone, whole block visible, plain background",
          frame="wide", against="boundary", count=4),
    _prop("bags", (0.90, 0.80, 0.70),
          "photograph of a pile of translucent rubbish bags at a collection point, "
          "several full bags heaped together, creased plastic, overcast daylight, one "
          "pile alone, whole pile visible, plain background",
          frame="wide", against="furnishing", count=3),
    _prop("mirror", (0.80, 0.25, 2.60),
          "photograph of a Japanese convex traffic mirror on an orange pole, round "
          "mirror in an orange frame with a hood over it, weathered, overcast "
          "daylight, one mirror alone, whole pole and mirror visible, plain background",
          shape="sign", frame="tall", against="furnishing", count=2),
    _prop("postbox", (0.55, 0.45, 1.35),
          "photograph of a Japanese red postbox on a pavement, cylindrical red steel "
          "body, posting slot with a hood, small collection plate, chipped paint, "
          "overcast daylight, one postbox alone, whole postbox visible, plain background",
          frame="tall", against="furnishing", count=1),
    _prop("blockwall", (2.40, 0.20, 1.30),
          "photograph of a Japanese concrete block wall, grey hollow blocks in courses "
          "with mortar joints, a capping course on top, weather staining and moss at "
          "the base, overcast daylight, one straight length of wall, whole wall "
          "visible, plain background",
          frame="wide", against="boundary", kind="run", count=8),
    _prop("bin", (0.60, 0.60, 0.95),
          "photograph of a Japanese street rubbish bin, dented steel body, round "
          "opening on top, faded recycling label, dirt around the base, overcast "
          "daylight, one bin alone, whole bin visible, plain background",
          shape="cylinder", frame="tall", against="furnishing", count=2),
    _prop("planter", (1.00, 0.60, 0.75),
          "photograph of a concrete street planter, weathered grey concrete with "
          "chipped edges, low shrubs and soil in the top, overcast daylight, one "
          "planter alone, whole planter visible, plain background",
          frame="wide", against="plot", count=3),
    _prop("cabinet", (0.70, 0.45, 1.45),
          "photograph of a grey steel utility cabinet on a pavement, riveted panels, "
          "ventilation louvres, warning stickers, rust at the base, overcast daylight, "
          "one cabinet alone, whole cabinet visible, plain background",
          frame="tall", against="plot", count=1),
))
