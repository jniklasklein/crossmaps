"""Transfer Hall: a 132 × 60 m open terminal with four parallel promenades.

Six spans, each with a meeting site and three one-sided visits. The repeated
ticket islands are a negative control: 1 and 13 even have identical baggage.
No site IDs, signs, visual codes or survey targets are rendered.
"""
import math
import random

from generate_world import load_materials, node, pose
from maze_furnishings import ALUMINUM, BLUE, BRASS, CREAM, INK, OCHRE, RED, SAGE, TEAL
from scene_geometry import Room


SPAN, PITCH = 22., 15.
COLOURS = (TEAL, RED, CREAM, BLUE, OCHRE, SAGE, INK, BRASS)
# Local XY and heading; all islands face the camera along local -Y.
STOPS = ((-1.10, -.45, 70), (-.43, .14, 81), (.32, .25, 97), (.96, -.31, 108))
MEETINGS = ('ticket', 'carousel', 'lounge', 'kiosk', 'parcel', 'cafe')


def _hall(r):
    a = r.model('concourse')
    for sign in (-1, 1):
        r.box(a, f'gable_{sign}', (66*sign, 0, 3), (.20,60,6), mat='plaster', radius=0)
        r.box(a, f'sill_{sign}', (0,30*sign,.56), (132,.20,1.12), mat='wood', radius=0)
        r.box(a, f'glazing_{sign}', (0,30*sign,3.56), (132,.10,4.88),
              (.53,.73,.81,1), radius=0, roughness=.22)
        for i in range(-21,22):
            r.box(a, f'mullion_{sign}_{i}', (3*i,30*sign,3.56), (.10,.19,4.88), INK,
                  radius=0, collide=False)
    for span in range(7):
        x = SPAN*(span-3)
        r.box(a, f'truss_{span}', (x,0,6.17), (.42,60,.34), INK, radius=0)
        for y in (-25,-9,9,25):
            r.cylinder(a, f'pier_{span}_{y}', (x,y,3), .32, 6, ALUMINUM)
            r.cylinder(a, f'guard_{span}_{y}', (x,y,.39), .42, .78, OCHRE)
    for y in (-15, 0, 15):
        r.box(a, f'roof_{y}', (0,y,6.42), (132,.36,.15), TEAL, radius=0)
        for offset in (-1, 1):
            r.box(a, f'inlay_{y}_{offset}', (0,y+offset*1.1,.001), (132,.10,.002),
                  BRASS, radius=0, collide=False)
    # Local pools of warm and cool fill, not a light per mesh.
    for i, (x, y, colour) in enumerate(((-11,-5,'.74 .59 .32 1'), (33,5,'.32 .61 .82 1'))):
        light = node(r.world, 'light', name=f'canopy_{i}', type='point')
        pose(light, (x,y,3.25))
        node(light, 'cast_shadows', 'false')
        node(light, 'diffuse', colour)
        node(light, 'specular', '.09 .09 .09 1')
        attenuation = node(light, 'attenuation')
        for field, value in (('range', 10), ('constant', .9), ('linear', .1), ('quadratic', .06)):
            node(attenuation, field, value)


def _case(r, a, k, x, y, h, pigment):
    """Ribbed luggage on casters, with contrasting trim and telescoping grip."""
    for j, dx in enumerate((-.16, .16)):
        r.cylinder(a, f'wheel_{k}_{j}', (x+dx,y-.08,.04), .04,.044,INK,
                   rpy=(math.pi/2,0,0), collide=False)
        r.box(a, f'trim_{k}_{j}', (x+dx,y-.136,.074+h/2), (.033,.016,h-.055),
              CREAM if pigment != CREAM else INK, radius=.004, collide=False)
        r.box(a, f'post_{k}_{j}', (x+.6*dx,y+.06,h+.16), (.019,.019,.19),
              ALUMINUM, radius=0, collide=False)
    r.box(a, f'case_{k}', (x,y,.07+h/2), (.46,.27,h), pigment, radius=.046)
    r.box(a, f'handle_{k}', (x,y+.06,h+.26), (.22,.04,.034), INK, collide=False)
    r.box(a, f'tag_{k}', (x-.07,y-.144,h*.72), (.095,.019,.066), mat='fabric', collide=False)


def _tickets(r, a, variant):
    # Preserve the structure down to the low collection tray, service grille
    # and bolts. Change the surrounding objects independently of the machines.
    r.box(a, 'canopy', (0,3.16,2), (4.4,1.55,.18), TEAL)
    for i, x in enumerate((-1.26,0,1.26)):
        r.box(a, f'shell_{i}', (x,3.28,.97), (.93,.79,1.94), INK, radius=.04)
        r.box(a, f'fascia_{i}', (x,2.88,.97), (.82,.092,1.72), mat='wood', radius=.015)
        r.box(a, f'screen_{i}', (x,2.81,1.35), (.62,.09,.45), BLUE)
        r.box(a, f'hood_{i}', (x,2.76,.81), (.57,.16,.25), ALUMINUM)
        r.box(a, f'tray_{i}', (x,2.67,.81), (.48,.035,.15), INK)
        r.box(a, f'slot_{i}', (x-.08,2.65,.84), (.25,.012,.02), CREAM, collide=False)
        for j in range(4):
            r.box(a, f'vent_{i}_{j}', (x-.084,2.82,.22+.06*j), (.45,.04,.024),
                  INK, radius=0, collide=False)
        r.cylinder(a,f'key_{i}',(x+.264,2.82,.38),.044,.076,BRASS,
                   rpy=(math.pi/2,0,0),collide=False)
    for i, x in enumerate((-1.88,-.65,.74,1.82)):
        _case(r,a,i,x,2.10+.19*((variant+i)%3),.40+.085*((i+variant)%4),
              COLOURS[(i*3+variant)%8])


def _carousel(r, a, variant):
    r.box(a, 'belt', (0,3.05,.27), (5.8,1.14,.47), INK, radius=.11)
    for i in range(19):
        r.box(a, f'roller_{i}', ((i-9)*.29,3.03,.51), (.281,1.06,.07),
              ALUMINUM, radius=.022, collide=False)
    r.box(a,'skirt',(0,2.475,.26),(5.4,.08,.28),mat='wood')
    for i in range(7):
        h = (.28,.43,.61)[(i+variant)%3]
        x = (i-3)*.74
        r.box(a, f'holdall_{i}', (x,2.95,.545+h/2), (.64,.5,h), COLOURS[(2*i+variant)%8],
              mat='fabric' if i%2 else None, radius=.065)
        r.box(a, f'band_{i}', (x-.15,2.69,.55+h/2), (.061,.041,h), CREAM, collide=False)
    for j,x in enumerate((-.94,.37,1.27)):
        _case(r,a,j,x,1.93+.26*(j%2), .43+j*.085, COLOURS[(j+variant)%8])


def _lounge(r, a, variant):
    for i,x in enumerate((-1.56,-.78,0,.78,1.56)):
        r.box(a,f'plinth_{i}',(x,3.11,.20),(.44,.49,.40),mat='wood')
        r.box(a,f'cushion_{i}',(x,3.08,.46),(.74,.65,.13),mat='fabric',radius=.056)
        r.box(a,f'backrest_{i}',(x,3.36,.79),(.74,.16,.64),COLOURS[(variant+i)%8],
              radius=.043,rpy=(-.12,0,0))
        r.box(a,f'armrest_{i}',(x-.39,3.03,.56),(.05,.46,.28),INK)
    _case(r,a,0,-1.23,1.95,.53,RED)
    _case(r,a,1,.76,2.39,.38,BLUE)
    for i,x in enumerate((-.16,1.66)):
        r.cylinder(a,f'stand_{i}',(x,2.15,.22),.083,.44,ALUMINUM)
        r.cylinder(a,f'tabletop_{i}',(x,2.15,.46),.29,.04,TEAL)
        r.vessel(a,f'cup_{i}',(x-.13,2.14,.48),[(.04,0),(.054,.14),(.045,.14),(.036,.01)],CREAM)


def _counter(r, a, variant, kind):
    rng = random.Random(4200+variant)
    width = {'kiosk': .68, 'parcel': .52, 'cafe': .86}[kind]
    r.box(a, 'partition', (0,3.65,1.25), (5.4,.22,2.5), mat='plaster')
    r.box(a, 'desk', (0,3.31,1.2), (4.5,.69,.07), mat='wood')
    r.box(a, 'awning', (0,3.19,2.48), (5.6,1.6,.18), COLOURS[variant%8])
    for i in range(5):
        x = (i-2)*width
        r.box(a, f'divider_{i}', (x-width/2,3.28,.58), (.04,.51,1.16), INK)
        for j in range(3):
            y = 3.48-rng.choice((.12,.18,.25))
            colour = rng.choice(COLOURS)
            z = .2+.375*j
            r.box(a,f'drawer_{i}_{j}',(x,y,z),(width-.045,.5,.36),colour,
                  mat='wood' if (i+j)%3==0 else None,radius=.016)
            r.box(a,f'pull_{i}_{j}',(x,y-.27,z+.055),(.20,.045,.045),
                  CREAM if colour!=CREAM else INK, collide=False)
    if kind=='cafe':
        for j,x in enumerate((-1.34,.04,1.34)):
            r.cylinder(a,f'foot_{j}',(x,2.14,.021),.21,.042,ALUMINUM)
            r.cylinder(a,f'stem_{j}',(x,2.14,.37),.055,.70,INK)
            r.cylinder(a,f'seat_{j}',(x,2.14,.72),.22,.11,RED)
    elif kind=='parcel':
        for i in range(5):
            h = rng.choice((.29,.46,.60))
            r.box(a,f'carton_{i}',((i-2)*.74,2.04+.3*(i%2),h/2),(.62,.44,h),
                  COLOURS[(i+variant)%8],mat='fabric',radius=.028)
    else:
        _case(r,a,0,-.7,2.12,.46,OCHRE)
        _case(r,a,1,1.18,2.28,.63,TEAL)


def populate(world, assets):
    """Return site IDs and stop poses only to the survey driver."""
    r = Room(world, assets, load_materials())
    _hall(r)
    sites = []
    for i in range(24):
        hall, role = divmod(i,4)
        lane = (hall%3,3,(hall+1)%3,(hall+2)%3)[role]
        x,y = SPAN*(hall-2.5), PITCH*(lane-1.5)
        yaw = (math.pi, -.36, 2.71, 0.)[lane]
        kind = (MEETINGS[hall], 'ticket', ('parcel','lounge','cafe')[hall%3],
                ('carousel','cafe','kiosk')[hall%3])[role]
        variant = 1 if i==13 else i
        slab = r.model(f'floor_{i}', (x,y,0))
        r.box(slab,'deck',(0,0,-.055),(SPAN,PITCH,.11),mat='floor',radius=0)
        m = r.model(f'{kind}_{i}',(x,y,0),yaw)
        if kind in ('kiosk','parcel','cafe'):
            _counter(r,m,variant,kind)
        else:
            {'ticket':_tickets,'carousel':_carousel,'lounge':_lounge}[kind](r,m,variant)
        c,s = math.cos(yaw), math.sin(yaw)
        sites.append(dict(id=i,kind=kind,poses=[
            [x+c*u-s*v,y+s*u+c*v,math.radians(degrees)+yaw] for u,v,degrees in STOPS]))
    return sites
