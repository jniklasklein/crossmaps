"""The archive annex: one real corridor, 17 open rooms and two distractor families.

All rooms face the same direction. Repeat the floor, lighting and survey
relative to each room, so the two bank types differ in furnishing rather
than camera path, sun direction or the pattern in the parquet. Room IDs
are for choosing and evaluating captures, never a feature of the images.
"""
import math
from pathlib import Path
import random

from generate_world import load_materials
import maze_furnishings as props
from scene_geometry import Room


COUNT, WIDTH, DEPTH, HALL = 17, 5., 5.5, 2.5
PAINT = (props.CREAM, props.TEAL, props.OCHRE, props.RED, props.BLUE,
         props.SAGE, props.BRASS, props.INK)
SWEEP = ((-1., 1.85, 76), (-.34, 2.16, 86), (.35, 2.30, 94), (1., 1.93, 104))


def _shell(r):
    a = r.model("annex")
    length = COUNT * WIDTH
    r.box(a, "corridor", (0, -HALL/2, -.05), (length, HALL, .1),
          mat="floor", radius=0)
    for label, y in (("north", DEPTH), ("south", -HALL)):
        r.box(a, label, (0, y, 1.4), (length, .14, 2.8), mat="plaster", radius=0)
    for i in range(COUNT+1):
        x = i * WIDTH - length/2
        start = -HALL if i in (0, COUNT) else 0
        r.box(a, f"partition_{i}", (x, (DEPTH+start)/2, 1.4),
              (.14, DEPTH-start, 2.8), mat="plaster", radius=0)


def _archive(r, link, variant):
    """Keep the heavy joinery fixed; vary bindings, stock, textile and tools."""
    rng = random.Random(20261216 + variant)
    r.box(link, "back", (0, 5.33, .71), (3.96, .08, 1.42), mat="wood")
    for i in range(4):
        r.box(link, f"shelf_{i}", (0, 5.06, .08+i*.44), (4., .49, .04), mat="wood")
    for i in range(5):
        r.box(link, f"stile_{i}", (i-2, 5.06, .72), (.055, .5, 1.44), mat="wood")
    for row in range(3):
        z = .10 + .44*row
        for bay in range(4):
            for col in range(3):
                if rng.random() < .13:
                    continue
                x = bay-1.5 + (col-1)*.30
                h = rng.choice((.21, .29, .36))
                d = rng.choice((.25, .31, .40))
                pigment = rng.choice(PAINT)
                name = f"case_{row}_{bay}_{col}"
                r.box(link, name, (x, 5.24-d/2, z+h/2), (.26, d, h),
                      pigment, radius=.009, collide=False)
                r.box(link, name+"_pull", (x, 5.229-d, z+.65*h), (.117, .026, .035),
                      props.INK if pigment == props.CREAM else props.CREAM,
                      radius=0, collide=False)
    # Independent depth layers at the rover's eye height, not just a painted facade.
    r.box(link, "hassock", (1.42, 4.24, .20), (.58, .54, .40),
          mat="fabric", radius=.057)
    r.box(link, "satchel", (-1.5, 4.11, .13), (.61, .38, .26),
          PAINT[(variant+2) % len(PAINT)], radius=.038)
    for i, x in enumerate((-1.69, -1.31)):
        r.box(link, f"strap_{i}", (x, 3.917, .135), (.04, .012, .22),
              props.INK, radius=0, collide=False)


def _varied(r, link, variant):
    """Other uses of the same suite: storage, mill, loading dock or lounge."""
    color = PAINT[variant]
    r.box(link, "wainscot", (0, 5.39, .75), (4.78, .06, 1.5), color)
    if variant % 4 == 0:
        for i in range(4):
            x = i-1.5
            r.box(link, f"cupboard_{i}", (x, 4.97, .44), (.94, .64, .88),
                  mat="wood", radius=.015)
            for j in range(3):
                z = .15+j*.285
                r.box(link, f"drawer_{i}_{j}", (x, 4.63, z),
                      (.87, .036, .235), PAINT[(i+2+variant) % 8], collide=False)
                r.box(link, f"grip_{i}_{j}", (x, 4.60, z), (.21, .04, .028),
                      props.INK, collide=False)
    elif variant % 4 == 1:
        for i in range(6):
            x, h = -.31*5+.62*i, (.63, 1.18, .95)[(i+variant) % 3]
            r.cylinder(link, f"tank_{i}", (x, 4.96, h/2), .26, h, PAINT[(i+variant) % 8])
            for j in (1, 4):
                r.cylinder(link, f"band_{i}_{j}", (x, 4.96, h*j/5),
                           .27, .046, props.ALUMINUM, collide=False)
    elif variant % 4 == 2:
        for i, n in enumerate((2, 1, 3, 1, 2)):
            for j in range(n):
                r.box(link, f"cargo_{i}_{j}", ((i-2)*.79, 4.85+.08*(i%2), .19+j*.38),
                      (.76, .64, .38), PAINT[(i+variant+j) % 8],
                      mat="wood" if (i+j)%3 == 0 else None, radius=.023)
    else:
        r.box(link, "bench", (0, 4.95, .19), (3.9, .71, .38), mat="wood")
        for i in range(5):
            x = (i-2)*.77
            r.box(link, f"seat_{i}", (x, 4.94, .46), (.74, .66, .16),
                  mat="fabric", radius=.06)
            r.box(link, f"cushion_{i}", (x, 5.17, .81), (.74, .16, .54),
                  PAINT[(variant+i) % 8], radius=.06)


def populate(world, assets=None):
    """Add geometry only to a lit SDF world. Return world-frame x/y/yaw sweeps."""
    if assets is None:
        assets = Path(__file__).resolve().parent / ".runtime" / "annex-assets"
    r = Room(world, assets, load_materials())
    _shell(r)
    rooms = []
    for i in range(COUNT):
        x = (i - COUNT//2)*WIDTH
        kind = "reference" if i == 0 else "similar" if i % 2 else "varied"
        link = r.model(f"suite_{i}", (x, 0, 0))
        r.box(link, "parquet", (0, DEPTH/2, -.05), (WIDTH, DEPTH, .1), mat="floor", radius=0)
        # Clear 1.5 m opening onto the shared corridor, behind every camera.
        for side in (-1, 1):
            r.box(link, f"jamb_{side}", (side*1.625, 0, 1.4),
                  (1.75, .14, 2.8), mat="plaster", radius=0)
        if kind == "varied":
            variant = i//2 - 1
            _varied(r, link, variant)
            offset = (-.69, .66)[variant//4]
        else:
            variant = (i+1)//2
            _archive(r, link, variant)
            offset = (0., -.28, .27)[variant//3]
        foreground = r.model(f"display_{i}", (x + offset, 4.58, 0))
        (props._workshop, props._garden, props._reading)[variant%3](r, foreground)
        rooms.append(dict(id=i, kind=kind,
                          poses=[[x+dx, y, math.radians(a)] for dx, y, a in SWEEP]))
    return rooms
