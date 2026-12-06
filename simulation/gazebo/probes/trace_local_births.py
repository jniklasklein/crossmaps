"""Read-only causal tracker trace. Label predictions only after each source replay ends."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from replay_part_links import load_inputs
from object_truth import ObjectTruth
from score_local_segmentation import replay_sources
import collab_compact_parts as compact
from collab_surface_boundaries import refine_surface_support


def trace(path,robot):
    _,frames,_=load_inputs(path)
    frames=[f for f in frames if f['robot_id']==robot]
    logs={}
    class Logged(compact.CompactPartTracks):
        def observe(self,**kw):
            # Record the real matcher's score matrix and post-decision owner;
            # do not replace its association or feed evaluation back into it.
            before=set(self.tracks); cache={}
            def profile(fr,event,_):
                if event=='return' and fr.f_code is compact.CompactPartTracks.observe.__code__:
                    cache.update(fr.f_locals)
            prev=sys.getprofile();sys.setprofile(profile)
            try:out=super().observe(**kw)
            finally:sys.setprofile(prev)
            old=cache.get('old',[]); rows=[]
            for i,(p,m,step) in enumerate(cache.get('patches',[])):
                s=cache['sim'][i]; j=int(np.argmax(s)) if old else None
                best=float(s[j]) if old else 0.
                assigned=next((k for k,t in self.tracks.items() if t[1] is p),None)
                event=('birth' if assigned not in before else 'update') if assigned is not None else (
                    'full' if best<.55 else 'weak' if best<.72 else 'rival')
                orig=self.tracks[228][0] if 228 in old else None
                rows.append((m,step,dict(event=event,owner=assigned,best=round(best,3),
                    best_prior=old[j] if old and best else None,
                    birth_center_delta_m_228=round(float(np.linalg.norm(orig.mid-p.mid)),3) if orig else None,
                    birth_dino_228=round(float(orig.dino@p.dino),3) if orig else None,
                    score_to_228=round(float(s[old.index(228)]),3) if 228 in old else None)))
            logs[kw['stamp_ns']]=(rows,set(old))
            return out
    replay_sources(frames,{'boundaries','compact'},compact_tracker=Logged)
    truth=json.loads((path/'probe-keyframe-truth.json').read_bytes())['frames']
    scene=ObjectTruth.from_sdf(path/'world'/'crossmaps_lab.sdf',physical_surfaces=True)
    targets={k:n for k,n in scene.instances.items() if n.startswith('tile_atrium/terracotta_')}
    output=[]; watched=[]
    for f in frames:
        z=f['depth']; step=max(2,int(np.ceil(max(z.shape[1]/320,z.shape[0]/192))))
        labels=scene.label(z,f['K'],np.asarray(truth[f['id']]['T_world_camera']),stride=step)
        visible={k:n for k,n in targets.items() if np.sum(labels==k)>=max(12,.00075*labels.size)}
        rows,old=logs[f['stamp_ns']]
        for mask,s,info in rows:
            if info['owner'] in (228,238):
                sample=labels[mask];known=sample[sample>=0]
                vals,cnts=np.unique(known,return_counts=True)
                voted={scene.instances.get(int(k),'background'):int(v) for k,v in zip(vals,cnts)}
                watched.append(dict(seq=f['seq'],elapsed_s=round((f['stamp_ns']-frames[0]['stamp_ns'])/1e9,2),
                                frame=f['id'],pixels=sample.size,label_votes=voted,**info))
        if not visible:continue
        native,_=refine_surface_support(f['rgb'],z,f['K'],f['surfaces'])
        # Fixed-frame counterfactual ONLY. Bypassing the duplicate veto here
        # does not birth tracks, affect later captures, or confirm shared links.
        with patch.object(compact,'_known_owner',return_value=False):
            alternatives=compact.regions(f['rgb'],z,f['K'],native)
        from collab_contact_regions import candidates
        raw=candidates(f['rgb'],z,step)
        for k,name in visible.items():
            def iou(m):
                return float(np.sum(m&(labels==k))/max(1,np.sum((m&(labels>=0))|(labels==k))))
            ranked=sorted(((iou(m),info) for m,s,info in rows if s==step),key=lambda r:-r[0])
            score,info=ranked[0] if ranked else (0.,{})
            output.append(dict(seq=f['seq'],frame=f['id'],target=name.rsplit('/',1)[1],best_iou=round(score,3),
                raw_contact_iou=round(max((np.sum(labels.ravel()[a]==k)/max(1,np.sum(labels==k)+np.sum(
                    (labels.ravel()[a]>=0)&(labels.ravel()[a]!=k))) for a in raw),default=0.),3),
                without_owner_veto=round(max((iou(a[0]) for a in alternatives),default=0.),3),
                owner_228_available=228 in old,**(info if score>=.35 else {})))
    return dict(run=path.name,robot=robot,source_captures=len(frames),watched_compact_tracks=watched,rows=output)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path)
    p.add_argument('--robot',default='rover_b');p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.output and (a.output.exists() or '.runtime' in a.output.resolve().parts):p.error('Choose a new path outside recordings')
    value=json.dumps(trace(a.run.resolve(),a.robot),indent=2,allow_nan=False)
    if a.output:
        with a.output.open('x') as dest:dest.write(value+'\n')
    else:print(value)
