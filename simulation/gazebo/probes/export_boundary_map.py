"""Export a bounded, derived PLY of the archived multi-view shared boundary evidence."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from replay_boundary_consensus import load
from collab_boundary_consensus import BoundaryConsensus
from collab_shared_projection import shared_bgr

VOXEL=.04
LIMIT=250_000
MAX_CAPTURES=128
REC=np.dtype([('key','<u8'),('xyz','<f4',(3,)),('d2','<f4'),('rep_core','u1'),
              ('lo','<u4'),('hi','<u4'),('veto','u1'),('observations','<u2'),('sources','u1')])
VERTEX=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('red','u1'),('green','u1'),('blue','u1'),
                 ('shared_id','<u4'),('trust','u1'),('source_bits','u1'),('captures','<u2')])


def spatial_priority(keys):
    """Order-independent bottom-K spatial hash, not cropping sorted X/Y/Z."""
    v=keys.astype(np.uint64,copy=False)
    v=(v^(v>>30))*np.uint64(0xbf58476d1ce4e5b9)
    v=(v^(v>>27))*np.uint64(0x94d049bb133111eb)
    return v^(v>>31)


class EvidenceCloud:
    """One observed endpoint per cell. Preserve positive/contradictory evidence separately."""
    def __init__(self,max_voxels):
        if not 1<=max_voxels<=LIMIT:raise ValueError('invalid export voxel budget')
        self.limit=max_voxels;self.cells=np.empty(0,REC);self.trimmed=False

    @staticmethod
    def reduce(a,*,is_capture):
        if not len(a):return a
        # Prefer a core measurement and then a real point closest to the voxel
        # centre, not an interpolated centroid. Final xyz tie-break is stable.
        order=np.lexsort((a['xyz'][:,2],a['xyz'][:,1],a['xyz'][:,0],a['d2'],
                          1-a['rep_core'],a['key']))
        a=a[order]
        starts=np.r_[0,np.flatnonzero(a['key'][1:]!=a['key'][:-1])+1]
        packed=a[starts].copy()
        packed['lo']=np.minimum.reduceat(a['lo'],starts)
        packed['hi']=np.maximum.reduceat(a['hi'],starts)
        packed['veto']=np.maximum.reduceat(a['veto'],starts)
        packed['sources']=np.bitwise_or.reduceat(a['sources'],starts)
        packed['observations']=1 if is_capture else np.add.reduceat(a['observations'],starts)
        return packed

    def add(self,xyz,owners,refined,support,source_bit):
        xyz=np.asarray(xyz)
        good=(owners>0)&np.isfinite(xyz).all(1)&(np.abs(xyz)<(2**20-1)*VOXEL).all(1)
        p=xyz[good].astype(np.float64)
        if not len(p):return
        q=np.floor(p/VOXEL).astype(np.int64);u=(q+2**20).astype(np.uint64)
        a=np.empty(len(p),REC);a['xyz']=p;a['key']=(u[:,0]<<42)|(u[:,1]<<21)|u[:,2]
        a['d2']=np.square((q+.5)*VOXEL-p).sum(1);a['rep_core']=(refined[good]>0)&(support[good]>=2)
        a['lo']=a['hi']=owners[good]
        a['veto']=refined[good]==0;a['sources']=source_bit;a['observations']=1
        merged=self.reduce(np.concatenate((self.cells,self.reduce(a,is_capture=True))),is_capture=False)
        if len(merged)>self.limit:
            priority=spatial_priority(merged['key'])
            merged=merged[np.argpartition(priority,self.limit-1)[:self.limit]]
            self.trimmed=True
        self.cells=merged

    def vertices(self,colors):
        cells=np.sort(self.cells,order='key')
        multi=cells['lo']!=cells['hi']
        disputed=multi|(cells['veto']!=0)
        trust=np.where(disputed,0,np.where(cells['rep_core']>0,2,1))
        owners=np.where(multi,0,cells['lo'])
        rgb=colors[owners].copy()
        rgb[trust==1]=np.rint(rgb[trust==1]*.32+np.array([90,95,99])*.68).astype(np.uint8)
        rgb[trust==0]=[240,83,78]
        v=np.empty(len(cells),VERTEX)
        for j,k in enumerate(('x','y','z')):v[k]=cells['xyz'][:,j]
        for j,k in enumerate(('red','green','blue')):v[k]=rgb[:,j]
        v['shared_id']=owners;v['trust']=trust;v['source_bits']=cells['sources'];v['captures']=cells['observations']
        return v


def save(out,verts,meta):
    if '.runtime' in out.resolve().parts or out.exists():raise ValueError('Choose a fresh output directory outside recordings')
    out.mkdir()
    header=('ply\nformat binary_little_endian 1.0\ncomment units metres\n'
            'comment trust 0 disputed 1 tentative 2 corroborated; shared_id lookup in manifest.json\n'
            f'element vertex {len(verts)}\nproperty float x\nproperty float y\nproperty float z\n'
            'property uchar red\nproperty uchar green\nproperty uchar blue\nproperty uint shared_id\n'
            'property uchar trust\nproperty uchar source_bits\nproperty ushort captures\nend_header\n').encode()
    h=hashlib.sha256()
    with (out/'boundaries.ply').open('xb') as f:
        for b in (header,verts.tobytes()):f.write(b);h.update(b)
    with (out/'manifest.json').open('x') as f:
        json.dump(dict(meta,ply_sha256=h.hexdigest(),points=len(verts),
                       disputed=int((verts['trust']==0).sum()),tentative=int((verts['trust']==1).sum()),
                       corroborated=int((verts['trust']==2).sum())),f,indent=2,allow_nan=False)


def export(d,out,max_voxels,stride):
    if '.runtime' in out.resolve().parts or out.exists():raise ValueError('Choose a fresh output directory outside recordings')
    cloud=EvidenceCloud(max_voxels)
    raw=(d/'probe-keyframe-truth.json').read_bytes()
    index=json.loads(raw)
    if not 0<len(index['frames'])<=MAX_CAPTURES:raise ValueError('Unsupported capture count')
    rows,gids,_,digest=load(d,stride,scheduled_pair=False)
    robots={r:1<<i for i,r in enumerate(sorted({f.robot for f in rows}))}
    if len(robots)>8:raise ValueError('Maximum 8 robots in vertex source bitset')
    m=BoundaryConsensus(voxel_m=VOXEL,max_captures=MAX_CAPTURES)
    for r in rows:m.observe(*r.args())
    for r in rows:
        new=m.refine(*r.args())[0]
        support=m.inspect(*r.args())['independent_support']
        cloud.add(r.xyz,r.code,new,support,robots[r.robot])
    colors=np.zeros((max(gids.values(),default=0)+1,3),np.uint8)
    for gid,code in gids.items():colors[code]=shared_bgr(gid)[::-1]
    vertices=cloud.vertices(colors)
    options=('voxel_m','min_baseline_m','max_surface_gap_m','max_ray_gap_m','cell_purity','min_views','vote_fraction',
             'max_cells_per_capture','max_captures')
    save(out,vertices,dict(schema=1,kind='derived_terminal_multiview_surface_confidence',run_id=d.name,
         capture_index_sha256=hashlib.sha256(raw).hexdigest(),estimator_cutoff_sha256=digest,analysis_stride=stride,
         source_bits=robots,shared_id={i:g for g,i in gids.items()},policy={k:getattr(m,k) for k in options},
         capture_count=len(rows),eligible_views=m.stats(),voxel_budget=max_voxels,spatial_hash_thinned=cloud.trimmed,
         coordinate_system='Metres in estimated terminal shared world coordinates; no Gazebo truth geometry or truth pose.',
         layer_0='Disputed: multiple actual shared IDs in cell, or measured opposition to current ID; red. Multi-ID cells have shared_id=0.',
         layer_1='Tentative: directly measured shared ownership without two independent supporting donor viewpoints; muted parent color.',
         layer_2='Corroborated: at least one measured sample supported by two spatially distinct other viewpoints; no observed conflict. Parent color. Not proof of correctness.',
         limits='Only measured, already shared pixels represented. Local/unassigned and empty space omitted. '
                'Each point is one real measured endpoint. RGB encodes confidence/identity, not the camera color. '
                'A frozen export, not a live registry; regenerate from the new estimate to reflect pose/identity revisions.'))
    return len(vertices)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path);p.add_argument('output_dir',type=Path)
    p.add_argument('--max-voxels',type=int,default=100000)
    p.add_argument('--stride',type=int,choices=(4,8,12,16),default=4)
    args=p.parse_args()
    try:print(export(args.run.resolve(),args.output_dir,args.max_voxels,args.stride),'measured surface cells')
    except (OSError,ValueError) as e:p.exit(1,str(e)+'\n')
