"""Switchback Works: a deterministic indoor route with three *different* meetings.

The rendered rooms, corridors and furnishings are mapping inputs. Place IDs,
target coordinates and waypoints are a conductor/evaluator manifest, not
features or initial poses given to the rovers' mapping pipelines.
"""
import hashlib
import json
import math
from pathlib import Path

from maze_furnishings import CREAM, INK, TEAL, BRASS, RED, BLUE, SAGE, dress_galleries
from scene_geometry import Room, _node, _pose

N, W, S, E = math.pi / 2, math.pi, -math.pi / 2, 0.
SPAWNS = {"rover_a": (-5.2, -6.1, S), "rover_b": (4.7, -5.8, E)}
LANDMARKS = {
    "reading_nook": ("Reading nook", (0., -2.03, .45)),
    "pump_gallery": ("Pump gallery", (.08, 2.60, .43)),
    "tile_atrium": ("Tiled winter garden", (.05, 7.38, .48)),
}
FURNISHINGS = ("original", "detailed")
ROUTE_VARIANTS = ("single-view", "two-view", "parallel-view", "atrium-revisit")


def itinerary(route_variant="two-view"):
    if route_variant not in ROUTE_VARIANTS:
        raise ValueError("Unknown maze route variant")
    def phase(name, kind, dwell, a, b, **extra):
        return dict(id=name,kind=kind,dwell_s=dwell,
                    routes={"rover_a":[list(p) for p in a],"rover_b":[list(p) for p in b]},**extra)

    def meet(key, left, right):
        target = LANDMARKS[key][1]
        def face(point):
            x,y=point
            return x,y,math.atan2(target[1]-y,target[0]-x)
        if route_variant in ("parallel-view","atrium-revisit"):
            # Side-by-side at the three galleries. Exact same landmark / dwell
            # as the wide-baseline course; the estimator gets no route hint.
            # Leave a physical gap even if one rover reaches a turn early.
            return phase(key,"rendezvous",30,[(-.34,left[1],N)],[(.34,right[1],N)],place_id=key)
        return phase(key,"rendezvous",30,[face(left)],[face(right)],place_id=key)

    # Barriers force a different approach from each wing, not two laps of
    # identical scenery. At any relative progress the planned centerlines
    # stay in separate lanes, ≥1.20 m apart in the historical wide arm and
    # ≥0.68 m in the parallel control.
    phases = [
        phase("separate_starts","separate_start",25,[SPAWNS["rover_a"]],[SPAWNS["rover_b"]]),
        phase("through_stack_and_loading_bays","transit",2,
              [(-3,-6.1,N),(-3,-3.8,E)],[(4.7,-4.8,W),(2.4,-4.8,N),(2.4,-3.8,W)]),
        meet("reading_nook",(-.63,-3.8),(.63,-3.8)),
        phase("service_chicanes","transit",2,
              [(-4.1,-3.8,N),(-4.1,-.25,E),(-2.3,-.25,N),(-2.3,.82,E)],
              [(3.6,-3.8,N),(3.6,.82,W)]),
        meet("pump_gallery",(-.67,.82),(.67,.82)),
        phase("through_winter_garden_doors","transit",2,
              [(-.67,1.62,W),(-3.6,1.62,N),(-3.6,5.55,E)],
              [(4.2,.82,N),(4.2,1.90,E),(4.9,1.90,N),(4.9,4.32,W),(2.62,4.32,N),(2.62,5.55,W)]),
        meet("tile_atrium",(-.70,5.55),(.70,5.55)),
    ]
    if route_variant == "single-view":
        return phases
    # One actual second camera position rather than counting repeats from a
    # parked rover. Stepping both poses back along their own viewing rays
    # leaves the same landmark in view during the following 43 cm approach.
    # These unscored approach holds can produce evidence but are not negative
    # places, repeated visits or extra main rendezvous in evaluation.
    expanded = []
    for stop in phases:
        if stop["kind"] == "rendezvous":
            def setback(robot):
                (x, y, heading), = stop["routes"][robot]
                return (x-.43*math.cos(heading), y-.43*math.sin(heading), heading)
            expanded.append(phase(stop["id"]+"_approach", "transit", 14,
                                  [setback("rover_a")], [setback("rover_b")],
                                  opportunity="unscored_shared_approach"))
        expanded.append(stop)
    if route_variant == "atrium-revisit":
        # The entire standard parallel-view route is an unchanged prefix.
        # Two distinct away positions, rather than treating a long parked
        # hold as multiple observations. Neither is a known negative: only
        # independently validated captured camera views establish absence.
        expanded.extend([
            phase("atrium_face_away","transit",18,[(-.34,5.55,S)],[(.34,5.55,S)]),
            phase("atrium_away_baseline","transit",18,[(-.48,4.74,S)],[(.48,4.74,S)]),
            phase("atrium_return","rendezvous",30,
                  [(-.56,5.42,math.atan2(7.-5.42,.56))],
                  [(.56,5.42,math.atan2(7.-5.42,-.56))],place_id="tile_atrium")])
    return expanded


def _architecture(r):
    link=r.model("maze_architecture")
    r.box(link,"parquet",(0,0,-.05),(14,16,.1),mat="floor",radius=0)
    def wall(name,x1,y1,x2,y2,color=None):
        x,y=(x1+x2)/2,(y1+y2)/2
        sx,sy=abs(x2-x1) or .14, abs(y2-y1) or .14
        r.box(link,name,(x,y,1.23),(sx,sy,2.46),mat="plaster",radius=0)
        if color:
            # Low colored enamel rails remain visible to the low RGB-D head.
            r.box(link,name+"_rail",(x,y,.29),(sx+.026,sy+.026,.29),color,
                  radius=.004,collide=False)
    wall("west",-7,-8,-7,8); wall("east",7,-8,7,8)
    wall("south",-7,-8,7,-8); wall("north",-7,8,7,8)
    wall("start_separator",.1,-8,.1,-4.81)
    wall("stack_return",-7,-5.13,-3.83,-5.13,RED)
    wall("loading_bay_return",.1,-5.26,3.67,-5.26,BLUE)
    wall("west_stack_door",-7,-1.61,-4.96,-1.61)
    wall("nook_back",-3.19,-1.61,2.70,-1.61)
    wall("east_loading_door",4.50,-1.61,7,-1.61,BLUE)
    wall("west_service_baffle",-7,.36,-3.16,.36,TEAL)
    wall("east_service_baffle",2.45,-1.61,2.45,-.06,BRASS)
    wall("west_passage",-7,3.11,-4.56,3.11)
    wall("pump_back",-2.65,3.11,3.99,3.11)
    wall("east_passage",5.81,3.11,7,3.11)
    wall("garden_baffle",3.49,5.06,7,5.06,SAGE)
    # The final doors open into a larger, high-contrast furnished atrium.
    wall("garden_alcove",-6.1,6.90,-3.9,6.90)


def _loading_and_stacks(r):
    # A faces a low, deep archivist's sorting counter; B faces a staggered
    # wall of blue cargo cases. No mesh copy of one start is used at the other.
    a=r.model("south_archive_counter",(-5.2,-7.49,0))
    r.box(a,"counter",(0,0,.36),(2.85,.54,.72),mat="wood",radius=.018)
    r.box(a,"worktop",(0,.03,.76),(3.02,.68,.08),CREAM,radius=.012)
    for i,w in enumerate((.86,.54,.52,.70)):
        x=(-.94,-.18,.40,1.04)[i]
        for j in range(2):
            r.box(a,f"file_{i}_{j}",(x,.285,.20+.32*j),(w,.033,.28),RED if i==0 else BRASS)
            r.box(a,f"handle_{i}_{j}",(x,.316,.22+.32*j),(.15,.027,.024),INK)
    for i in range(3):
        r.box(a,f"paper_reel_{i}",(-.8+i*.48,.02,.89),(.34,.25,.16+.035*i),CREAM)
    b=r.model("east_dispatch_dock",(6.41,-5.87,0))
    for i,(x,y,w,h) in enumerate(((-.10,-.90,.58,.50),(.13,-.25,.54,.91),
                                  (-.22,.39,.68,.63),(.19,1.11,.47,1.12))):
        r.box(b,f"case_{i}",(x,y,h/2),(.54,w,h),BLUE if i!=1 else TEAL,radius=.018)
        for j in (-1,1):
            r.box(b,f"strap_{i}_{j}",(x-.276,y+j*w*.30,h/2),(.02,.045,h),BRASS)
        r.box(b,f"pocket_{i}",(x-.29,y,.66*h),(.015,.14,.064),CREAM)
    r.box(b,"duct",(.26,-.15,1.28),(.26,2.4,.22),INK,radius=.04)


def _reading_nook(r):
    # The different-depth spines, inset gaps and upholstery are actual 3-D
    # geometry; the verifier does not have to OCR text or rely on flat paint.
    m=r.model("reading_nook",(0,-1.96,0))
    r.box(m,"cabinet_back",(0,.14,.52),(2.57,.10,1.04),mat="wood")
    for z in (.11,.47,.87):
        r.box(m,"shelf_"+str(z),(0,0,z),(2.6,.35,.043),mat="wood")
    for x in (-1.28,-.32,.61,1.28):
        r.box(m,"stile_"+str(x),(x,.0,.49),(.045,.35,.97),mat="wood")
    for row,z in enumerate((.132,.492)):
        for i,x in enumerate((-1.16,-1.02,-.85,-.71,-.55,-.18,-.01,.15,.31,.47,.79,.94,1.10)):
            h=(.19,.27,.24,.30,.32)[(i+row*3)%5]
            d=(.20,.27,.24)[(i+row)%3]
            r.box(m,f"binding_{row}_{i}",(x,-.01,z+h/2),(.115,d,h),
                  (RED,BLUE,BRASS,SAGE,CREAM)[(i*3+row)%5],radius=.007)
            r.box(m,f"foil_{row}_{i}",(x,-.015-d/2,z+h*.60),(.074,.012,.025),
                  CREAM if i%3 else INK,radius=0,collide=False)
    r.box(m,"ottoman",(1.60,-.44,.19),(.57,.56,.38),mat="fabric",radius=.04)
    return m


def _pump_gallery(r):
    m=r.model("pump_gallery",(0,2.82,0))
    r.box(m,"equipment_base",(0,0,.08),(2.68,.57,.16),INK,radius=.018)
    for i,(x,height,color) in enumerate(((-.92,.62,TEAL),(-.49,.41,RED),(.31,.79,TEAL))):
        r.cylinder(m,f"reservoir_{i}",(x,0,.16+height/2),.19,height,color)
        for j,t in enumerate((.17,.83)):
            r.cylinder(m,f"band_{i}_{j}",(x,0,.16+t*height),.198,.027,BRASS)
        r.cylinder(m,f"lid_{i}",(x,0,.18+height),.204,.04,INK)
    r.box(m,"control_box",(.94,-.02,.52),(.48,.33,.72),CREAM,radius=.02)
    for i,x in enumerate((.83,1.04)):
        r.cylinder(m,f"gauge_{i}",(x,-.196,.68),.075,.021,INK,rpy=(N,0,0),collide=False)
        r.box(m,f"needle_{i}",(x,-.211,.69),(.012,.008,.076),BRASS,
              rpy=(0,.33-.72*i,0),collide=False)
    for i,z in enumerate((.27,.38)):
        r.cylinder(m,f"manifold_{i}",(-.29,-.24,z),.027,1.66,BRASS,rpy=(0,N,0),collide=False)
    for i,x in enumerate((-.92,-.49,.31)):
        r.cylinder(m,f"valve_{i}",(x,-.24,.48+.04*i),.052,.19,RED)
    return m


def _atrium(r):
    m=r.model("tile_atrium",(0,7.46,0))
    r.box(m,"tile_back",(0,.085,.65),(2.90,.16,1.30),CREAM)
    # Offset courses and a continuous blue-green wave in glazed tile.
    for row in range(5):
        for col in range(12):
            x=-1.24+col*.218+.061*(row%2)
            height=2+round(1.4*math.sin(col*.55))
            color=(TEAL if row<height else BRASS if row==height else CREAM)
            r.box(m,f"tile_{row}_{col}",(x,-.009,.15+row*.228),(.211,.018,.214),
                  color,radius=.004,collide=False,roughness=.26)
    r.box(m,"window_seat",(-1.50,-.37,.29),(.72,.62,.085),mat="wood")
    for i,x in enumerate((-1.72,-1.3)):
        r.box(m,f"seat_leg_{i}",(x,-.37,.13),(.075,.50,.26),SAGE)
    plant=r.model("atrium_rubber_plant",(1.47,7.02,0))
    visual=_node(plant,"visual",name="leaves_and_terracotta")
    _pose(visual,(0,0,0),(N,0,0))
    mesh=Path(__file__).parent/"object_assets/potted_plant_02/potted_plant_02_1k.gltf"
    _node(_node(_node(visual,"geometry"),"mesh"),"uri",mesh.resolve(strict=True).as_uri())
    _node(visual,"cast_shadows","true")
    collision=_node(plant,"collision",name="pot")
    _pose(collision,(0,0,.168)); cyl=_node(_node(collision,"geometry"),"cylinder")
    _node(cyl,"radius",.237); _node(cyl,"length",.336)
    r.visual_count+=1; r.triangle_count+=69806
    return m


def build_maze(world,assets,materials,furnishings="detailed",route_variant="two-view"):
    if furnishings not in FURNISHINGS:
        raise ValueError("Unknown maze furnishing treatment")
    if route_variant=="atrium-revisit" and furnishings!="detailed":
        raise ValueError("Atrium revisit requires the detailed crate, watering can and pots")
    r=Room(world,assets,materials)
    scene=_node(world,"scene")
    _node(scene,"ambient",".56 .55 .53 1"); _node(scene,"background",".69 .73 .77 1")
    _node(scene,"shadows","true")
    light=_node(world,"light",type="directional",name="clerestory_daylight")
    _pose(light,(1,2,6)); _node(light,"direction",".20 -.25 -.94")
    _node(light,"diffuse",".90 .88 .84 1"); _node(light,"specular",".20 .20 .19 1")
    _node(light,"cast_shadows","true")
    _architecture(r); _loading_and_stacks(r)
    reading, pump, atrium = _reading_nook(r), _pump_gallery(r), _atrium(r)
    if furnishings=="detailed":
        dress_galleries(r, reading, pump, atrium)
    phases=itinerary(route_variant)
    manifest=dict(schema=1,id="rendezvous_maze_v1",appearance="distinct",dimensions_m=[14,16],
                  furnishings=furnishings,route_variant=route_variant,
                  route_sha256=hashlib.sha256(json.dumps(phases,sort_keys=True,separators=(",",":")).encode()).hexdigest(),
                  spawns={k:list(p) for k,p in SPAWNS.items()},phases=phases,
                  landmarks={k:{"label":label,"target_xyz":list(pos)} for k,(label,pos) in LANDMARKS.items()},
                  notes="Separate stockroom and loading dock, then three different shared places. "
                        "Between holds visibility is not scored as a known negative.")
    return (dict(name="Switchback Works",dimensions_m=[14,16],visuals=r.visual_count,
                 triangles=r.triangle_count,description="Three transverse galleries, staggered passages and two distinct start bays."),
            manifest)
