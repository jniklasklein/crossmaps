"""Read-only paired purity check on original source RGB-D and identical sampled points.

This scores removal of questionable support from a local owner, not recognition
of new objects. A lost primary point is a cost, not ignored as unknown coverage.
"""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import time

import numpy as np
from replay_part_links import load_inputs
from score_entities import surface_votes, BACKGROUND
from object_truth import ObjectTruth
from collab_surface_boundaries import refine_surface_support


def score(run):
    backend,frames,_=load_inputs(run)
    arms={}; elapsed=[]
    for f in frames:
        start=time.perf_counter()
        cleaned,_=refine_surface_support(f['rgb'],f['depth'],f['K'],f['surfaces'])
        elapsed.append(time.perf_counter()-start)
        arms[f['id']]=cleaned
    # Only now open the judge. No name, label image or pose enters refinement.
    truth=json.loads((run/'probe-keyframe-truth.json').read_text())['frames']
    gt=ObjectTruth.from_sdf(run/'world'/'crossmaps_lab.sdf',physical_surfaces=True)
    owners=defaultdict(lambda:[Counter(),Counter()])
    obs=changed=drop=cnt=0
    for f in frames:
        dep,K=f['depth'],f['K'];labels=gt.label(dep,K,np.asarray(truth[f['id']]['T_world_camera']),stride=4)
        for before,after in zip(f['surfaces'],arms[f['id']]):
            eid=before.get('entity_id')
            if eid is None or str(eid).startswith('mask:'):continue
            obs+=1;cnt+=len(before['points_camera'])
            vox=lambda s:surface_votes(s['points_camera'],dep,K,labels,gt.instances,4)
            left=vox(before);right=left
            if after is not before:
                changed+=1;drop+=len(before['points_camera'])-len(after['points_camera']);right=vox(after)
            o=owners[(f['robot_id'],eid)];o[0].update(left);o[1].update(right)
    totals=Counter();target={};mixed=[0,0]
    for key,(before,after) in owners.items():
        if not before:continue
        name,n=before.most_common(1)[0]
        if name!=BACKGROUND and not name.startswith('architecture/'):
            for i,row in enumerate((before,after)):
                total=sum(row.values())
                mixed[i]+=total>0 and (row[name]/total)<.80
                totals['primary_'+str(i)]+=row[name];totals['other_'+str(i)]+=total-row[name]
        if name=='tile_atrium/potting_crate':
            target[str(key)]=dict(original=dict(before),retained=dict(after))
    return dict(run_id=run.name,frames=len(frames),mean_ms=round(np.mean(elapsed)*1000,2),
                owned_native_surface_captures=obs,changed_native_surface_captures=changed,native_points=cnt,
                withheld_native_points=drop,pooled_majority_furnishing_owner_votes=totals,
                furnishing_owners_below_80_pct=mixed,crate_owners=target)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('run',type=Path)
    print(json.dumps(score(cli.parse_args().run.resolve()),indent=2))
