"""Independent four-camera-view sanity check of native visible-entity text search.

Choose both rover captures nearest the midpoint of each completed atrium visit
before looking at a single owner, query score, or GT label. No fresh inference
of masks/IDs. The RGB-D/CLIP ranker receives neither labels nor simulated poses.
"""
import argparse
import json
from pathlib import Path

from replay_part_links import APP,load_inputs
from collab_config import load_config
from collab_clip_query import TextQueryEncoder,camera_entities,effective_space,QueryUnavailable
from collab_shared_projection import projection_from_keyframe
from score_entities import load_cohort,uid
from score_recorded_shared_ids import meeting_pair
from score_scene_graph import node_names,observation_votes


TARGETS={'watering can':('tile_atrium/watering_can',),'wooden crate':('tile_atrium/potting_crate',),
         'terracotta pot':tuple('tile_atrium/terracotta_'+str(i) for i in range(3))}


def run(path):
    path=Path(path).resolve()
    _,frames,_=load_inputs(path)
    config=load_config(APP/'.runtime/collaboration'/('benchmark-'+path.name)/'config.json')
    frozen=json.loads((path/'probe-keyframe-truth.json').read_text())
    route=json.loads((path/'route.json').read_text())
    if path.name!=route.get('run_id') or route.get('status')!='completed':raise ValueError('Need the original complete route')
    captures={}
    for phase in ('tile_atrium','atrium_return'):
        pair=meeting_pair(route['windows'],frozen['frames'],phase)
        if pair is None:raise ValueError('No paired retained views for '+phase)
        captures.update({fid:phase for fid in pair[1:]})
    rows=[]
    encoder=TextQueryEncoder(); embeddings={}
    for f in frames:
        if f['id'] not in captures:continue
        key,space=effective_space(config,f['robot_id'])
        if f['feature_space_id']!=space:raise ValueError('Recording uses a different encoder')
        b=encoder.bundle(key,None,True)
        raster=projection_from_keyframe(f,0)
        for query in TARGETS:
            if (key,query) not in embeddings:embeddings[key,query]=encoder.text(b,query)
            try:ranked=camera_entities(f,raster,embeddings[key,query],{})['entities']
            except QueryUnavailable:ranked=[]
            rows.append(dict(capture=f['id'],robot=f['robot_id'],session=f['session_id'],phase=captures[f['id']],
                             query=query,ranked=[(r['rank'],r['local_id']) for r in ranked]))
    # Grade AFTER inference. Local only on purpose: no route-end ID backdating.
    oracle=load_cohort(path,physical_surfaces=True,include_point_votes=True)
    votes=observation_votes(oracle,frames)
    for row in rows:
        robot,fid=row['robot'],row['capture']
        names=node_names(votes.get(fid,{}))
        candidates=[(rank,names.get(uid('entity',robot,row['session'],raw))) for rank,raw in row.pop('ranked')]
        relevant=set(TARGETS[row['query']]) & oracle['visibility'][robot][fid]
        row.update(visible=bool(relevant),candidates=len(candidates),
                   best_correct_rank=min((rank for rank,n in candidates if n in relevant),default=None),
                   top_named=candidates[0][1] if candidates else None)
        row.pop('session')
    scored=[r for r in rows if r['visible']]
    return dict(run_id=path.name,captures=len(captures),native_local_only=True,
        model='/'.join(key),eligible=len(scored),
        top1=sum(r['best_correct_rank']==1 for r in scored),
        top3=sum(0<(r['best_correct_rank'] or 1000)<=3 for r in scored),
        absent_from_ranked=sum(r['best_correct_rank'] is None for r in scored),rows=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path)
    args=p.parse_args()
    print(json.dumps(run(args.run),indent=2,allow_nan=False))
