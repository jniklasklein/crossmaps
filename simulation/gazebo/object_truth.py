"""Evaluation-only instance labels for the generated maze and furnished office.

Render the *static visuals* of this trial's SDF in the calibrated optical
frame. A pixel is scoreable only if its measured axial depth agrees with the
foremost rendered surface. No local/optimized pose, segment, embedding or
association decision participates. Nothing here publishes into ROS.
"""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlparse
import xml.etree.ElementTree as ET

import numpy as np


UNKNOWN, BACKGROUND = -1, 0

# Fixed independently of estimated planes, camera data and proposed identities.
# One continuous physical slab is one entity. Painted rails belong to their
# supporting wall; a coplanar wall separated by a doorway has a different ID.
MAZE_WALLS = frozenset('west east north south start_separator stack_return loading_bay_return '
                       'west_stack_door nook_back east_loading_door west_service_baffle '
                       'east_service_baffle west_passage pump_back east_passage garden_baffle '
                       'garden_alcove'.split())


def physical_instance_key(model, visual):
    if model == 'maze_architecture':
        if visual == 'parquet':
            return 'architecture/floor/parquet'
        wall = visual.removesuffix('_rail')
        if wall in MAZE_WALLS:
            return 'architecture/wall/' + wall
    return instance_key(model, visual)


def office_instance_key(model, visual, physical_surfaces=False):
    """Ground truth from build_room's construction, never its estimated segment IDs."""
    if model=='room_architecture':
        if visual=='oak_floor':
            return 'architecture/floor/oak' if physical_surfaces else BACKGROUND
        m=re.fullmatch(r'(back|front|left|right)_(wall|skirting)',visual)
        if m:return 'architecture/wall/'+m[1] if physical_surfaces else BACKGROUND
    elif model=='recycling_bins':
        if visual in ('bin0','bin1'):return 'office/'+visual
    elif model=='oak_bookshelf':
        m=re.match(r'(book_\d+_\d+)_',visual)
        if m:return 'office/'+m[1]
        m=re.fullmatch(r'archive_(?:box|handle)(\d+)',visual)
        if m:return 'office/archive_box'+m[1]
        if visual.startswith(('back','side','shelf')):return 'office/bookshelf'
    elif model=='workbench':
        if visual.startswith(('monitor_','screen')):return 'office/monitor'
        if visual.startswith(('keyboard','key_')):return 'office/keyboard'
        if visual.startswith(('coffee','cup_handle')):return 'office/cup'
        if visual.startswith(('notebook','mouse')):return 'office/'+visual
        if visual.startswith(('desktop','leg_','foot_','crossbar','cable_tray')):return 'office/workbench'
    elif model in ('office_chair','upholstered_stool','cardboard_carton_0','cardboard_carton_1',
                   'side_window','radiator','oak_door','potted_rubber_plant','wall_power_0','wall_power_1'):
        return 'office/'+model
    return UNKNOWN


def instance_key(model, visual):
    """A fixed physical-instance ontology, independent of predictions.

    Structural stuff (walls, floor, tilework, fixed ducts/plinths/pipes) is
    background; unrecognised furnishings are *unknown*, never background.
    Shelf books and potted vessels are separate even when touching.
    """
    if model == 'maze_architecture':
        # Only this named static architectural shell is stuff.
        return BACKGROUND
    if model == 'south_archive_counter':
        if re.fullmatch(r'paper_reel_\d+', visual):
            return f'{model}/{visual}'
        if re.fullmatch(r'counter|worktop|(?:file|handle)_\d+_\d+', visual):
            return f'{model}/filing_counter'
    if model == 'east_dispatch_dock':
        if visual == 'duct':
            return BACKGROUND
        m = re.fullmatch(r'(?:case|strap|pocket)_(\d+)(?:_-?\d+)?', visual)
        if m:
            return f'{model}/cargo_case_{m[1]}'
    if model == 'reading_nook':
        m = re.fullmatch(r'(?:binding|foil)_(\d+_\d+)', visual)
        if m:
            return f'{model}/book_{m[1]}'
        for prefix, key in (
                ('cabinet_back|shelf_.*|stile_.*', 'bookcase'), ('ottoman', 'ottoman'),
                ('returns_table_.*', 'returns_table'), ('lamp_.*', 'lamp'),
                ('atlas_.*', 'atlas'), ('journal_.*', 'journal'), ('pamphlet_.*', 'pamphlet')):
            if re.fullmatch(prefix, visual):
                return f'{model}/{key}'
    if model == 'pump_gallery':
        if re.fullmatch(r'equipment_base|manifold_\d+', visual):
            return BACKGROUND
        m = re.fullmatch(r'(?:reservoir|band|lid|valve)_(\d+)(?:_\d+)?', visual)
        if m:
            return f'{model}/reservoir_{m[1]}'
        for prefix, key in (('control_box|gauge_.*|needle_.*', 'control_panel'),
                            ('tool_chest|chest_.*', 'toolbox'),
                            ('motor_.*|drive_hub|flange_bolt_.*', 'electric_motor'),
                            ('valve_stem|wheel_.*', 'handwheel')):
            if re.fullmatch(prefix, visual):
                return f'{model}/{key}'
    if model == 'tile_atrium':
        if re.fullmatch(r'tile_back|tile_\d+_\d+', visual):
            return BACKGROUND
        if re.fullmatch(r'terracotta_\d+', visual):
            return f'{model}/{visual}'
        for prefix, key in (('window_seat|seat_leg_.*', 'bench'),
                            ('potting_crate_bottom|crate_.*', 'potting_crate'),
                            ('watering_can|watering_rose|can_.*', 'watering_can')):
            if re.fullmatch(prefix, visual):
                return f'{model}/{key}'
    if (model, visual) == ('atrium_rubber_plant', 'leaves_and_terracotta'):
        return f'{model}/potted_plant'
    return UNKNOWN


def _pose(node):
    p = node.find('pose')
    if p is not None and (p.get('relative_to') or p.get('rotation_format') or p.get('degrees')):
        raise ValueError('Unsupported static SDF pose convention')
    x,y,z,r,p,yaw = map(float, node.findtext('pose', '0 0 0 0 0 0').split())
    sr,sp,sy = np.sin([r,p,yaw])
    cr,cp,cy = np.cos([r,p,yaw])
    return np.array([[cy*cp,cy*sp*sr-sy*cr,cy*sp*cr+sy*sr,x],
                     [sy*cp,sy*sp*sr+cy*cr,sy*sp*cr-cy*sr,y],
                     [-sp,cp*sr,cp*cr,z], [0,0,0,1.]])


@lru_cache(maxsize=256)
def _dae(path):
    # This intentionally supports only generated Z-up, metre, identity-node
    # visual meshes, not arbitrary COLLADA with animation or scene transforms.
    root = ET.parse(path).getroot()
    if (root.findtext('{*}asset/{*}up_axis') != 'Z_UP'
            or root.find('{*}asset/{*}unit').get('meter') != '1'
            or any(root.find('.//{*}'+tag) is not None for tag in ('matrix','rotate','scale','translate'))):
        raise ValueError('Expected generated metre/Z-up mesh')
    mesh = root.find('.//{*}geometry/{*}mesh')
    xyz = np.fromstring(mesh.findtext('{*}source[@id="positions"]/{*}float_array'), sep=' ').reshape(-1,3)
    faces = mesh.find('{*}triangles')
    inputs = faces.findall('{*}input')
    fields = 1 + max(int(e.get('offset')) for e in inputs)
    index = int(next(e for e in inputs if e.get('semantic')=='VERTEX').get('offset'))
    f = np.fromstring(faces.findtext('{*}p'), dtype=int, sep=' ').reshape(-1,3,fields)[:,:,index]
    return xyz[f]


def _primitive(geometry):
    box = geometry.findtext('box/size')
    if box:
        half = np.fromstring(box,sep=' ')/2
        # Two triangles per side.
        xyz = np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])*half
        quad = np.array([[0,1,3,2],[4,6,7,5],[0,4,5,1],[2,3,7,6],[0,2,6,4],[1,5,7,3]])
        return xyz[quad[:,[0,1,2,0,2,3]].reshape(-1,3)]
    c = geometry.find('cylinder')
    if c is None:
        raise ValueError('Unsupported maze primitive')
    radius, height = float(c.findtext('radius')), float(c.findtext('length'))
    angle = np.arange(64)*np.pi/32
    ring = np.stack((radius*np.cos(angle), radius*np.sin(angle)),axis=1)
    lo, hi = [np.column_stack((ring,np.full(len(ring),z))) for z in (-height/2,height/2)]
    lx, hx = np.roll(lo,-1,axis=0), np.roll(hi,-1,axis=0)
    center = lambda p: np.broadcast_to([0,0,p[0,2]],p.shape)
    return np.concatenate([np.stack(x,axis=1) for x in
                           ((lo,lx,hi),(hi,lx,hx),(lo,lx,center(lo)),(hi,hx,center(hi)))])


def _plant(path):
    # The bundled glTF consists of three translated, indexed nodes. Render
    # alpha-cut foliage as UNKNOWN occluders (we don't decode alpha textures)
    # rather than treating leaf quads as opaque, scoreable foliage.
    data = json.loads(path.read_text())
    buffers = [(path.parent / b['uri']).read_bytes() for b in data['buffers']]
    def array(i):
        a = data['accessors'][i]
        v = data['bufferViews'][a['bufferView']]
        if v.get('byteStride') or 'sparse' in a:
            raise ValueError('Unsupported plant vertex layout')
        n = {'SCALAR':1, 'VEC3':3}[a['type']]
        dtype = {5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']]
        return np.frombuffer(buffers[v['buffer']], dtype, count=n*a['count'],
                             offset=v.get('byteOffset',0)+a.get('byteOffset',0)).reshape(-1,n)
    for node_id in data['scenes'][data['scene']]['nodes']:
        node = data['nodes'][node_id]
        if any(k in node for k in ('children','scale','rotation','matrix')):
            raise ValueError('Unsupported plant node transform')
        for part in data['meshes'][node['mesh']]['primitives']:
            xyz = array(part['attributes']['POSITION']) + np.array(node.get('translation',[0,0,0]))
            yield xyz[array(part['indices']).reshape(-1,3)], (
                data['materials'][part['material']].get('alphaMode','OPAQUE') != 'OPAQUE')


def _clipped(triangles, labels, near):
    """Clip triangles that cross the optical near plane; no projection behind camera."""
    mixed = []
    ids = []
    for tri, label in zip(triangles, labels):
        poly = []
        for i in range(3):
            a, b = tri[i-1], tri[i]
            if (a[2] >= near) != (b[2] >= near):
                poly.append(a+(b-a)*((near-a[2])/(b[2]-a[2])))
            if b[2] >= near:
                poly.append(b)
        for i in range(1,len(poly)-1):
            mixed.append([poly[0],poly[i],poly[i+1]])
            ids.append(label)
    return np.asarray(mixed).reshape(-1,3,3), np.asarray(ids,dtype=labels.dtype)


def _rasterize(tris, ids, K, shape, stride):
    """Vectorized CPU z-buffer, perspective-correct inverse depth at pixel centers."""
    h,w = shape
    u = (K[0,0]*tris[:,:,0]+K[0,1]*tris[:,:,1])/tris[:,:,2]/stride + K[0,2]/stride
    v = K[1,1]*tris[:,:,1]/tris[:,:,2]/stride + K[1,2]/stride
    x0 = np.maximum(0,np.ceil(u.min(axis=1))).astype(np.int64)
    y0 = np.maximum(0,np.ceil(v.min(axis=1))).astype(np.int64)
    x1 = np.minimum(w-1,np.floor(u.max(axis=1))).astype(np.int64)
    y1 = np.minimum(h-1,np.floor(v.max(axis=1))).astype(np.int64)
    ax, ay = u[:,0]-u[:,2], v[:,0]-v[:,2]
    bx, by = u[:,1]-u[:,2], v[:,1]-v[:,2]
    det = ax*by-ay*bx
    keep = (x1>=x0)&(y1>=y0)&(np.abs(det)>1e-9)
    x0,y0,dx,dy,ax,ay,bx,by,det,ux,vy,iz,ids = (
        a[keep] for a in (x0,y0,x1-x0+1,y1-y0+1,ax,ay,bx,by,det,u[:,2],v[:,2],1/tris[:,:,2],ids))
    counts=dx*dy
    cum=np.r_[0,np.cumsum(counts)]
    zbuf=np.full(h*w,np.inf)
    labels=np.full(h*w,UNKNOWN,np.int32)
    start=0
    # Bound temporary arrays (regardless of triangle count).
    while start < len(counts):
        end=max(start+1, int(np.searchsorted(cum,cum[start]+64000,side='right'))-1)
        g=np.repeat(np.arange(start,end),counts[start:end])
        offsets=np.arange(len(g))-(cum[g]-cum[start])
        x,y=x0[g]+offsets%dx[g],y0[g]+offsets//dx[g]
        ex,ey=x-ux[g],y-vy[g]
        a=(ex*by[g]-ey*bx[g])/det[g]
        b=(ax[g]*ey-ay[g]*ex)/det[g]
        valid=(a>=-1e-8)&(b>=-1e-8)&(a+b<=1+1e-8)
        g,a,b,y,x=[f[valid] for f in (g,a,b,y,x)]
        z=1/(a*iz[g,0]+b*iz[g,1]+(1-a-b)*iz[g,2])
        pix=y*w+x
        np.minimum.at(zbuf,pix,z)
        nearest=(z<=zbuf[pix])
        labels[pix[nearest]]=ids[g[nearest]]
        start=end
    return labels.reshape(h,w), zbuf.reshape(h,w)


class ObjectTruth:
    def __init__(self, tris, ids, instances):
        self.triangles = np.asarray(tris,dtype=float).reshape(-1,3,3)
        self.ids = np.asarray(ids,dtype=np.int32)
        self.instances = dict(instances)

    @classmethod
    def from_sdf(cls, path, *, physical_surfaces=False, layout='maze'):
        path=Path(path)
        world=ET.parse(path).getroot().find('world')
        marker={'maze':'maze_architecture','office':'room_architecture'}.get(layout)
        if not marker or world is None or world.find(f'model[@name="{marker}"]') is None:
            raise ValueError(f'Expected the generated {layout} layout for instance scoring')
        identify=((lambda m,v:office_instance_key(m,v,physical_surfaces)) if layout=='office'
                  else physical_instance_key if physical_surfaces else instance_key)
        blocks=[]
        for model in world.findall('model'):
            if model.findtext('static','false').strip().lower()!='true':
                continue  # dynamic geometry rejected by measured-depth consistency
            for link in model.findall('link'):
                base=_pose(model) @ _pose(link)
                for vis in link.findall('visual'):
                    key=identify(model.get('name'),vis.get('name'))
                    T=base@_pose(vis)
                    geom=vis.find('geometry')
                    mesh=geom.find('mesh')
                    if mesh is None:
                        parts=[(_primitive(geom),False)]
                    else:
                        uri=urlparse(mesh.findtext('uri'))
                        if uri.scheme not in ('file','') or uri.netloc or mesh.find('scale') is not None:
                            raise ValueError('Expected unscaled local simulation mesh')
                        m=path.parent/unquote(uri.path)
                        if m.suffix=='.dae':
                            # Recover a copied/moved run with stale absolute SDF
                            # URIs only from its own world/assets (not older runs).
                            m=path.parent/'assets'/m.name
                            parts=[(_dae(m),False)]
                        elif m.name=='potted_plant_02_1k.gltf':
                            parts=_plant(Path(__file__).parent/'object_assets'/'potted_plant_02'/m.name)
                        else:
                            raise ValueError('Unknown visual mesh: '+m.name)
                    for tris,masked in parts:
                        blocks.append((tris @ T[:3,:3].T + T[:3,3],UNKNOWN if masked else key))
        names=sorted({k for _,k in blocks if isinstance(k,str)})
        instances={i+1:name for i,name in enumerate(names)}
        lookup={v:k for k,v in instances.items()}
        return cls(np.concatenate([b for b,_ in blocks]),
                   np.concatenate([np.full(len(b),lookup.get(k,k)) for b,k in blocks]),instances)

    def label(self, depth_m, K, T_world_optical, stride=1):
        """Return labels for depth_m[::stride,::stride] (axial metres).

        Conservative axial depth tolerance: 2 cm + 0.5% of range; no hit,
        invalid depth, unsupported geometry and occluding dynamic objects are
        unknown. Labels 1..N are stable instance keys via self.instances.
        """
        depth=np.asarray(depth_m)
        K,T=np.asarray(K,dtype=float),np.asarray(T_world_optical,dtype=float)
        if (not isinstance(stride,int) or not 1<=stride<=64 or depth.ndim!=2 or
                not 0<depth.size<=4096*4096 or K.shape!=(3,3) or T.shape!=(4,4) or
                not np.isfinite(T).all() or not np.isfinite(K).all() or
                min(K[0,0],K[1,1])<=0 or abs(K[1,0])>1e-8 or not np.allclose(K[2],[0,0,1]) or
                not np.allclose(T[3],[0,0,0,1]) or not np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-5)
                or not np.isclose(np.linalg.det(T[:3,:3]),1.,atol=1e-5)):
            raise ValueError('Expected calibrated axial depth and a rigid world-from-optical pose')
        sample=depth[::stride,::stride]
        tris=(self.triangles-T[:3,3]) @ T[:3,:3]
        near=.05
        z=tris[:,:,2]
        # Frustum reject before allocating clipping/projection for the rest
        # of the map (e.g. a 70k triangle plant in the distant atrium).
        X=K[0,0]*tris[:,:,0]+K[0,1]*tris[:,:,1]+K[0,2]*z
        Y=K[1,1]*tris[:,:,1]+K[1,2]*z
        keep=(z>=near).any(axis=1)&(X>=0).any(axis=1)&(X<depth.shape[1]*z).any(axis=1)&(
            Y>=0).any(axis=1)&(Y<depth.shape[0]*z).any(axis=1)
        tris,ids=tris[keep],self.ids[keep]
        inside=(tris[:,:,2]>=near).all(axis=1)
        clipped,cids=_clipped(tris[~inside],ids[~inside],near)
        tris=np.concatenate((tris[inside],clipped))
        ids=np.concatenate((ids[inside],cids))
        labels,expected=_rasterize(tris,ids,K,sample.shape,stride)
        good=np.isfinite(sample)&(sample>0)&np.isfinite(expected)
        good[good]=abs(expected[good]-sample[good])<=(.02+.005*sample[good])
        labels[~good]=UNKNOWN
        return labels
