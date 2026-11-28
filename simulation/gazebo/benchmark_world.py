"""Paired visual-alias benchmark: two translated copies of one furnished room.

Only material parameters and 2D albedo pixels vary with the appearance
condition. All render geometry (including sign faces), physics geometry,
lighting, calibration and routes stay fixed. No runtime downloads or fonts.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import zlib

from scene_geometry import Room, _collada, _node, _pose

NORTH, WEST, SOUTH = math.pi / 2, math.pi, -math.pi / 2
CENTERS = {"rover_a": -4.5, "rover_b": 4.5}
WHITE = (.92, .91, .87, 1)
CHARCOAL = (.14, .16, .17, 1)
THEMES = {
    "archive": dict(title="ARCHIVE", subtitle="COLLECTIONS", accent=(.68, .28, .08, 1),
                    ink=(59, 31, 25), band=(224, 149, 70), textile="wood"),
    "biolab": dict(title="BIO LAB", subtitle="SPECIMENS", accent=(.05, .41, .40, 1),
                   ink=(17, 52, 66), band=(81, 206, 173), textile="fabric"),
    "forum": dict(title="FORUM", subtitle="MAIN GALLERY", accent=(.22, .29, .48, 1),
                  ink=(31, 49, 86), band=(248, 193, 96), textile="wood"),
}
# Original compact sign lettering, rasterized on a face (never relief geometry).
FONT = {
    "A":(14,17,17,31,17,17,17), "B":(30,17,17,30,17,17,30),
    "C":(15,16,16,16,16,16,15), "D":(30,17,17,17,17,17,30),
    "E":(31,16,16,30,16,16,31), "F":(31,16,16,30,16,16,16),
    "G":(14,17,16,23,17,17,14), "H":(17,17,17,31,17,17,17),
    "I":(31,4,4,4,4,4,31), "L":(16,16,16,16,16,16,31),
    "M":(17,27,21,21,17,17,17), "N":(17,25,25,21,19,19,17),
    "O":(14,17,17,17,17,17,14), "P":(30,17,17,30,16,16,16),
    "R":(30,17,17,30,20,18,17), "S":(15,16,16,14,1,1,30),
    "T":(31,4,4,4,4,4,4), "U":(17,17,17,17,17,17,14),
    "V":(17,17,17,17,17,10,4), "Y":(17,17,10,4,4,4,4),
    " ":(0,)*7,
}


def png_rgb(path, width, height, pixels):
    def chunk(kind, data):
        return struct.pack(">I", len(data))+kind+data+struct.pack(">I", zlib.crc32(kind+data))
    rows = b"".join(b"\0"+pixels[row*width*3:(row+1)*width*3] for row in range(height))
    path.write_bytes(b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR", struct.pack(">2I5B", width,height,8,2,0,0,0))
                     +chunk(b"IDAT",zlib.compress(rows))+chunk(b"IEND",b""))
    return path


def painted_plaster(assets, source):
    """Bake teal pigment into the existing CC0 1k plaster; preserve relief/UV.

    PBR albedo is baked rather than relying on per-renderer diffuse modulation.
    Read the JPEG luminance channel directly. Finder uses the existing vision
    environment; bare Homebrew Python can use Gazebo's libjpeg-turbo decoder.
    """
    size = 1024
    try:
        from PIL import Image
    except ImportError:
        decoder = shutil.which("djpeg") or "/opt/homebrew/opt/jpeg-turbo/bin/djpeg"
        if not Path(decoder).is_file():
            raise RuntimeError("Paint treatment needs Pillow or libjpeg-turbo djpeg")
        pgm = subprocess.check_output([decoder,"-grayscale","-dct","int","-pnm",str(source)],timeout=10)
        header,sep,luma = pgm.partition(b"\n255\n")
        if not sep or header.split() != [b"P5",b"1024",b"1024"]:
            raise ValueError("Unexpected plaster map format")
    else:
        with Image.open(source) as im:
            if im.format != "JPEG" or im.size != (size,size):
                raise ValueError("Expected bundled 1024-square plaster albedo")
            im.draft("L",im.size)
            luma = im.convert("L").tobytes()
    if len(luma) != size*size:
        raise ValueError("Truncated plaster albedo")
    # Multiplication lookup tables preserve the photograph's local variation.
    pixels=bytearray(size*size*3)
    for i,gain in enumerate((.27,1.12,.96)):
        pixels[i::3] = luma.translate(bytes(min(255,round(v*gain)) for v in range(256)))
    return png_rgb(assets/"teal_white_plaster_02.png",size,size,pixels)


def sign_texture(assets, name, words=None):
    """A physical room nameplate, independent of host fonts or image libraries."""
    theme = THEMES[name]
    lettering = THEMES[words] if words is not None else theme
    width, height = 512, 192
    pixels = bytearray(bytes(theme["ink"]) * (width * height))

    def rect(x, y, w, h, color):
        for row in range(y, y+h):
            begin = 3*(row*width+x)
            pixels[begin:begin+3*w] = bytes(color)*w

    def letters(text, x, y, scale, color):
        for ch in text:
            for j, bits in enumerate(FONT[ch]):
                for i in range(5):
                    if bits & (16 >> i):
                        rect(x+i*scale, y+j*scale, scale, scale, color)
            x += 6*scale

    rect(0, 0, 18, height, theme["band"])
    letters(lettering["title"], 43, 26, 10, (248, 246, 232))
    rect(44, 115, 420, 3, theme["band"])
    letters(lettering["subtitle"], 44, 139, 4, (239, 235, 219))

    path = assets / (name+("_"+words if words else "")+"_nameplate.png")
    return png_rgb(path,width,height,pixels)


def nameplate(r, link, xyz, theme):
    """2.00 × 0.75 m plate, outward normal -X, upright unit-square UVs."""
    x,y,z = xyz
    r.box(link, "plate_back", (x+.012,y,z), (.018,2.02,.77), CHARCOAL, radius=.008)
    path = r.assets/"wayfinding_face.dae"
    if not path.exists():
        _collada(path, [(0,1,-.375),(0,-1,-.375),(0,-1,.375),(0,1,.375)],
                 [(-1,0,0)]*4, [(0,0),(1,0),(1,1),(0,1)], [(0,1,2),(0,2,3)])
    visual = _node(link,"visual",name="printed_nameplate")
    _pose(visual, xyz)
    _node(_node(_node(visual,"geometry"),"mesh"),"uri",path.resolve().as_uri())
    r.material(visual,(1,1,1,1),"sign_"+theme)
    r.visual_count += 1
    r.triangle_count += 2


def furnish_twin(r, label, cx, finish, sign=None, wall_finish="plaster"):
    t = THEMES[finish]
    link = r.model(label, (cx,-2.5,0))
    # Entire room defined ONCE in local coordinates, not independently authored.
    # Individual floors share UV origin in the two room-local frames.
    r.box(link,"parquet",(0,0,-.05),(8.84,7,.10),mat="floor",radius=0)
    for name,xyz,size in (
        ("east",(4.36,0,1.4),(.12,7,2.8)), ("west",(-4.36,0,1.4),(.12,7,2.8)),
        ("south",(0,-3.44,1.4),(8.84,.12,2.8)),
        ("north_left",(-2.66,3.44,1.4),(3.52,.12,2.8)),
        ("north_right",(2.66,3.44,1.4),(3.52,.12,2.8)),
        # Sightline screen blocks the starting view through the open door,
        # including lidar rays. The routes go around its west end.
        ("privacy_screen",(0,1.65,.84),(1.85,.16,1.68))):
        r.box(link,name,xyz,size,mat=wall_finish,radius=0)
    r.box(link,"east_dado",(4.276,0,.28),(.035,6.73,.56),t["accent"],radius=.003)
    nameplate(r,link,(4.267,0,1.04),sign or finish)
    # Knee-high, varied-depth objects visible to a camera at ~0.10 m.
    for i,(x,y,w,h) in enumerate(((3.42,-1.72,1.10,.68),(3.68,1.77,.84,.88))):
        r.box(link,f"cabinet_{i}",(x,y,h/2),(.55,w,h),WHITE,"wood",radius=.016)
        for drawer in range(3):
            z = .10+drawer*(h-.12)/3
            r.box(link,f"drawer_{i}_{drawer}",(x-.286,y,z),(.022,w-.05,h/3-.04),t["accent"],radius=.004)
            r.box(link,f"pull_{i}_{drawer}",(x-.31,y,z+.02),(.035,.19,.022),CHARCOAL,radius=.005)
        for j in range(4):
            r.box(link,f"binder_{i}_{j}",(x-.02,y-.27+j*.15,h+.12),(.32,.095,.24),
                  (1,1,1,1),"finish_"+finish,radius=.006)
            r.box(link,f"binder_label_{i}_{j}",(x-.185,y-.27+j*.15,h+.14),(.003,.055,.1),WHITE,radius=0,collide=False)
    r.box(link,"worktop",(1.2,-2.65,.75),(1.68,.72,.075),mat="wood",radius=.018)
    for i,dx in enumerate((-.73,.73)):
        for j,dy in enumerate((-.26,.26)):
            r.box(link,f"leg_{i}_{j}",(1.2+dx,-2.65+dy,.36),(.045,.045,.72),CHARCOAL)
    for i in range(3):
        r.box(link,f"tray_{i}",(1.20,-2.65,.818+i*.06),(.43,.33,.055),t["accent"],radius=.012)


def gallery(r):
    link = r.model("shared_gallery")
    r.box(link,"gallery_floor",(0,3.5,-.05),(18,5,.10),mat="floor",radius=0)
    for name,xyz,size in (("north",(0,5.94,1.4),(18,.12,2.8)),
                          ("west",(-8.94,3.5,1.4),(.12,5,2.8)),
                          ("east",(8.94,3.5,1.4),(.12,5,2.8)),
                          ("center_join",(0,1.0,1.4),(.20,.12,2.8))):
        r.box(link,name,xyz,size,mat="plaster",radius=0)
    # North wall installation faces -Y. Its sign/colour, low furniture, binder
    # spines and brushed hardware supply features spanning several depths.
    exhibit = r.model("forum_exhibit",(0,5.76,0),NORTH)
    nameplate(r, exhibit,(0,0,.77),"forum")
    for i, (x,y,w,h) in enumerate(((-.42,1.48,.64,.55),(-.66,-1.34,.76,.42),(-.27,2.65,.60,.88))):
        r.box(exhibit,f"pedestal_{i}",(x,y,h/2),(.38,w,h),mat="wood",radius=.012)
        for j in range(5):
            c = ((.22,.35,.40,1),(.68,.40,.17,1),(.43,.27,.37,1))[(i+j)%3]
            r.box(exhibit,f"book_{i}_{j}",(x-.02,y-.22+j*.10,h+.12+.009*(j%2)),(.26,.083,.24+.018*(j%2)),c,radius=.004)
            r.box(exhibit,f"book_label_{i}_{j}",(x-.153,y-.22+j*.10,h+.14),(.001,.057,.048),WHITE,radius=0,collide=False)
    for i,x in enumerate((-7.7,-3.8,3.4,7.7)):
        r.box(link,f"gallery_bench_{i}",(x,5.0,.41),(1.15,.40,.09),mat="wood",radius=.02)
        for j,dx in enumerate((-.45,.45)):
            r.box(link,f"bench_end_{i}_{j}",(x+dx,5.,.19),(.08,.34,.38),CHARCOAL)


def itinerary():
    """Fixed world poses for the driver; first and final heading in radians."""
    def phase(name,kind,dwell,route):
        return dict(id=name,kind=kind,dwell_s=dwell,
                    routes={k:route(cx, -1 if k=="rover_a" else 1) for k,cx in CENTERS.items()})
    return [
        phase("twin_rooms","alias_negative",35,lambda x,s:[[x,-2.5,0]]),
        phase("exit_rooms","transit",1,lambda x,s:[[x-1.65,-2.5,NORTH],[x-1.65,.22,0],[x,.22,NORTH],[x,1.85,NORTH]]),
        phase("approach_gallery","transit",1,lambda x,s:[[x,2.90,0 if s<0 else WEST]]),
        phase("gallery_encounter","rendezvous",35,lambda x,s:[[s*.56,2.90,NORTH]]),
        phase("separate","transit",5,lambda x,s:[[s*2.8,2.25,0 if s>0 else WEST],[s*5.8,3.32,NORTH]]),
        phase("gallery_return","rendezvous",35,lambda x,s:[[s*3.8,3.50,0 if s<0 else WEST],[s*.56,3.50,NORTH]]),
    ]


def build_suite(world, assets, materials, appearance):
    if appearance not in ("distinct","identical","text-only","paint-only","text-and-paint"):
        raise ValueError("Unknown benchmark appearance")
    materials = dict(materials)
    for name, theme in THEMES.items():
        materials["sign_"+name] = {"albedo":sign_texture(assets,name)}
        # Same mesh and UV map; photographic albedo/normal/roughness vary.
        materials["finish_"+name] = dict(materials[theme["textile"]], scale_m=.65)
    r = Room(world,assets,materials)
    scene = _node(world,"scene")
    _node(scene,"ambient",".57 .57 .55 1"); _node(scene,"background",".68 .72 .76 1"); _node(scene,"shadows","true")
    light = _node(world,"light",type="directional",name="daylight")
    _pose(light,(1,2,6)); _node(light,"direction",".16 .26 -.96")
    _node(light,"diffuse",".86 .89 .92 1"); _node(light,"specular",".19 .19 .19 1"); _node(light,"cast_shadows","true")
    east = "biolab" if appearance == "distinct" else "archive"
    east_sign = east
    wall_finish = "plaster"
    if appearance in ("paint-only","text-and-paint"):
        wall_finish = "painted_plaster"
        r.materials[wall_finish] = dict(materials["plaster"],
            albedo=painted_plaster(assets,materials["plaster"]["albedo"]))
    if appearance in ("text-only","text-and-paint"):
        east_sign = "archive_biolab"
        r.materials["sign_"+east_sign] = {"albedo":sign_texture(assets,"archive",words="biolab")}
    furnish_twin(r,"west_suite",CENTERS["rover_a"],"archive")
    furnish_twin(r,"east_suite",CENTERS["rover_b"],east,east_sign,wall_finish)
    gallery(r)
    phases = itinerary()
    plan_digest = hashlib.sha256(json.dumps(phases, sort_keys=True,separators=(",",":")).encode()).hexdigest()
    manifest = dict(schema=1,id="twin_rooms_v1",appearance=appearance,route_sha256=plan_digest,
                    dimensions_m=[18,12],spawns={k:[cx,-2.5,0] for k,cx in CENTERS.items()},
                    phases=phases,room_signs={"west_suite":"ARCHIVE","east_suite":"ARCHIVE" if east_sign=="archive" else "BIO LAB"},
                    room_walls={"west_suite":"plaster","east_suite":wall_finish},
                    notes="Routes are scripted world XY/yaw poses, not observations. Phase labels describe controlled holds, not a complete visibility oracle.")
    return dict(name="Twin suites and forum",dimensions_m=[18,12],visuals=r.visual_count,
                triangles=r.triangle_count,description="Opaque, congruent suites; occluded exits and a common furnished gallery."), manifest
