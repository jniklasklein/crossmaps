"""Print studio: a calibrated offline geometry & link stressor, not Gazebo.

Pinhole rays intersect textured, occluding boxes. RGB and axial depth share
pixel centers. Only pixel-derived features are sent: grid-patch colour,
contrast, gradient and colour histograms in the descriptor slots, NOT learned
DINO/CLIP features or ground-truth segment IDs. No tracking across captures.
Do not pool this fixture with learned-feature results on recorded drives.

studio: A and B survey a long studio from opposite ends, several seconds apart.
moved: the rolling racks changed locations between the two surveys.
alias: B is in an optically identical duplicate studio 18 m away. All inputs
       MUST be identical to 'studio'; only evaluation knows there is no overlap.
"""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from alignment_pairs import all_pairs, geometry, worker_settings
from collab_backend import identifier


WIDTH, HEIGHT = 480, 270
K = np.array([[310., 0, (WIDTH-1)/2], [0, 310., (HEIGHT-1)/2], [0, 0, 1.]])
ASSETS = Path(__file__).resolve().parents[1]/'material_assets'
CASES = ('studio', 'moved', 'alias')
CORNERS = np.indices((2,2,2)).reshape(3,-1).T
PALETTE = ((53, 78, 175), (98, 122, 34), (175, 118, 52), (46, 159, 220),
           (99, 76, 80), (155, 95, 155), (96, 188, 155), (199, 205, 218))


@lru_cache(maxsize=4)
def _texture(name):
    path = ASSETS/name/(name+'_diff_1k.jpg')
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f'Cannot load studio texture {path.name}')
    return img


@lru_cache(maxsize=64)
def _portfolio(seed):
    """Patterned screen prints on the front of the storage cases."""
    rng = np.random.default_rng(seed)
    color = PALETTE[seed % len(PALETTE)]
    image = cv2.resize(_texture('denim_fabric_03'), (320, 220))
    image = np.clip(image.astype(float)*.48 + .68*np.array(color), 0, 255).astype(np.uint8)
    cream = (196, 224, 238)
    ink = (38, 29, 21)
    for i in range(13):
        x,y = map(int,rng.integers((10,10),(310,210)))
        radius = int(rng.integers(5,36))
        paint = (cream, ink, color)[i%3]
        if i%2:
            cv2.circle(image,(x,y),radius,paint, -1 if i%3 else 5,cv2.LINE_AA)
        else:
            cv2.rectangle(image,(x-radius,y-radius),(x+radius,y+radius),paint,-1)
    cv2.rectangle(image,(117,155),(203,169),ink,-1)
    cv2.rectangle(image,(2,2),(317,217),ink,4)
    return image


def _scene(moved):
    # Boxes are specified as minima and maxima in metres. Only rendering sees
    # their structure. Texture lookup has no access to the camera or frame ID.
    wood = _texture('oak_wood_planks')
    plaster = _texture('white_plaster_02')
    yield (-6,-2,-.08),(6,5.1,0),_texture('wood_floor')
    yield (-6,5,0),(6,5.1,3.8),plaster
    yield (-6,-2,3.6),(6,5.1,3.7),plaster
    for x in (-6,5.95):
        yield (x,-2,0),(x+.05,5,3.8),wood
    for j in range(5):
        x = -5.7 + 2.32*j
        for edge in (x,x+2.10):
            yield (edge,4.52,0),(edge+.05,4.99,2.4),wood
        for row in range(4):
            z = .15+row*.56
            yield (x,4.50,z),(x+2.12,5,z+.05),wood
            for col in range(3):
                left = x+.1+col*.66
                n = j*12+row*3+col
                if n%7 == 1:
                    continue
                yield ((left,4.56+.04*(n%3),z+.05),
                       (left+.59,4.98,z+.47-.06*(n%4)),_portfolio(n))
    # Foreground geometry creates parallax, occlusions and changing visibility.
    for i,x in enumerate((-4.4,-1.7,1.3,4.0)):
        if moved:
            x += (.8,-.4,.75,-.3)[i]
        y = 3.28 if i%2 else 3.05
        yield (x,y,.11),(x+1.12,y+.61,.72),wood
        yield (x-.04,y-.03,.72),(x+1.16,y+.65,.79),plaster
        yield (x+.18,y+.08,.79),(x+.78,y+.53,1.19),_portfolio(60+i)


def _pose(x,y,angle):
    # World axes: x right, y forward, z up. Camera: x right, y down, z forward.
    c,s = np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))
    return np.array([[c,0,s,x],[-s,0,c,y],[0,-1.,0,.82],[0,0,0,1.]])


def _render(world,scene):
    yy,xx = np.indices((HEIGHT,WIDTH),dtype=np.float32)
    rays = np.stack((xx,yy,np.ones_like(xx)),axis=-1) @ (world[:3,:3] @ np.linalg.inv(K)).T
    origin = world[:3,3]
    rgb = np.zeros((HEIGHT,WIDTH,3),np.uint8)
    depth = np.full((HEIGHT,WIDTH),np.inf,np.float32)
    for lo,hi,material in scene:
        # Restrict the ray test to a conservative pixel rectangle. For boxes
        # straddling the near plane (e.g. floor), test the whole image.
        corners = np.where(CORNERS,hi,lo)
        p = (corners-origin) @ world[:3,:3] @ K.T
        x0,y0,x1,y1 = 0,0,WIDTH,HEIGHT
        if np.all(p[:,2] <= .15):
            continue
        if np.all(p[:,2] > .15):
            projected = p[:,:2]/p[:,2:]
            x0,y0 = np.maximum(0,np.floor(projected.min(axis=0)).astype(int))
            x1,y1 = np.minimum([WIDTH,HEIGHT],np.ceil(projected.max(axis=0)).astype(int)+1)
            if x0>=x1 or y0>=y1:
                continue
        for i in range(3):
            if lo[i] <= origin[i] <= hi[i]:
                continue
            plane = lo[i] if origin[i]<lo[i] else hi[i]
            with np.errstate(divide='ignore'):
                d = (plane-origin[i])/rays[y0:y1,x0:x1,i]
            y,x = np.nonzero((d>.15)&(d<depth[y0:y1,x0:x1]))
            if not len(x):
                continue
            z = d[y,x]
            x += x0
            y += y0
            a,b = [(1,2),(0,2),(0,1)][i]
            u = (origin[a]+z*rays[y,x,a]-lo[a])/(hi[a]-lo[a])
            v = (hi[b]-origin[b]-z*rays[y,x,b])/(hi[b]-lo[b])
            mask = (u>=0)&(u<=1)&(v>=0)&(v<=1)
            y,x = y[mask],x[mask]
            if not len(x):
                continue
            h,w = material.shape[:2]
            tex = material[(v[mask]*(h-1)).astype(int),(u[mask]*(w-1)).astype(int)]
            rgb[y,x] = tex * (.71, .97, .87)[i]
            depth[y,x] = z[mask]
    if not np.isfinite(depth).all():
        raise ValueError('Camera outside enclosed studio')
    depth = np.rint(depth*500)*.002
    return cv2.GaussianBlur(rgb,(3,3),.65), depth


def _descriptor(crop):
    """A fixed 64-D image feature, computed entirely from the crop's pixels."""
    hsv = cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
    color = cv2.calcHist([hsv],[0,1],None,[8,4],[0,180,0,256]).ravel()
    small = cv2.resize(crop,(4,2),interpolation=cv2.INTER_AREA).astype(np.float32)
    grey = cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
    dx = cv2.Sobel(grey,cv2.CV_32F,1,0)
    dy = cv2.Sobel(grey,cv2.CV_32F,0,1)
    mag,ang = cv2.cartToPolar(dx,dy)
    direction = np.histogram(ang,bins=8,range=(0,2*np.pi),weights=mag)[0]
    def norm(a):
        return a/max(float(np.linalg.norm(a)),1e-6)
    return np.concatenate([norm(np.sqrt(color)),.65*norm(small.ravel()-112),
                           .4*norm(np.sqrt(direction))]).astype(np.float32)


def _observe(rgb,depth):
    pooled = [_descriptor(rgb[y:y+135,x:x+160]) for y in (0,135) for x in (0,160,320)]
    surfaces = []
    for y in range(0,HEIGHT,90):
        for x in range(0,WIDTH,60):
            crop = rgb[y:y+90,x:x+60]
            # Frame-specific patch only: no inferred tracks or renderer masks.
            region = depth[y:y+90:9,x:x+60:6]
            v,u = np.indices(region.shape)
            pix = np.stack((x+u*6,y+v*9,np.ones_like(v)),axis=-1).reshape(-1,3)
            xyz = (pix @ np.linalg.inv(K).T)*region.reshape(-1,1)
            quality = min(1.,.35 + cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY).std()/90)
            surfaces.append(dict(points_camera=xyz.astype(np.float32),quality=quality,
                                 dino=_descriptor(crop),clip=None))
    return np.concatenate(pooled),surfaces


def _route(robot):
    for i in range(16):
        if robot=='rover_a':
            yield 20.*i, _pose(-4.5+.6*i,.7+.18*np.sin(i),8*np.sin(i*.65))
        else:
            yield 20.*i+7., _pose(4.35-.57*i,1.08+.25*np.cos(i),-11*np.cos(i*.8))


def captures(case='studio'):
    if case not in CASES:
        raise ValueError('Unknown studio case')
    frames,gt = [],{}
    for r,robot in enumerate(('rover_a','rover_b')):
        scene = list(_scene(case=='moved' and r==1))
        route = list(_route(robot))
        origin = np.linalg.inv(route[0][1])
        session = f'studio-{r}'
        for i,(arrival,pose) in enumerate(route):
            rgb,depth = _render(pose,scene)
            pooled,surfaces = _observe(rgb,depth)
            key = identifier('keyframe',robot,session,i+1)
            for j,patch in enumerate(surfaces):
                patch['local_id'] = f'{key}:{j}'
            # Local egomotion has small cumulative error and an unknown origin.
            local = origin @ pose
            local[0,3] += (1-2*r)*.002*i
            frame = dict(id=key,robot_id=robot,source_id=f'{robot}:{session}',session_id=session,
                         seq=i+1,stamp_ns=int((arrival+1)*1e9),arrival_s=arrival,
                         received_monotonic=arrival,calibration_id='pinhole-studio-v1',
                         rgb=rgb,depth=depth,K=K.copy(),T_local_camera=local,
                         feature_space_id='pixel-hsv-grad-v1',global_descriptor=pooled,
                         surfaces=surfaces)
            frames.append(frame)
            gt[key] = pose.copy()
            if case=='alias' and r==1:
                gt[key][0,3] += 18.
    frames.sort(key=lambda f:f['arrival_s'])
    return frames,gt


def fixture(case='studio',workers=4):
    """Return causal frames, config, exhaustive native check grid and separate truth."""
    frames,gt = captures(case)
    pairs = list(all_pairs(frames))
    cfg = dict(shadow_mode=False,verifications_per_keyframe=2,min_visual_inliers=12,
               min_overlap=.25,max_registration_rmse=.065)
    def verify(pair):
        q,t = pair
        return (q['id'],t['id']),geometry.verify_rgbd(
            q,t,min_inliers=cfg['min_visual_inliers'], min_overlap=cfg['min_overlap'],
            max_rmse=cfg['max_registration_rmse'],matcher_mode='auto')
    with worker_settings(len(frames)), ThreadPoolExecutor(max_workers=workers) as pool:
        grid = dict(pool.map(verify,pairs))
    return frames,cfg,grid,gt
