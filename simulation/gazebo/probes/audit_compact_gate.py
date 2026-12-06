"""Explain where recorded local pot tracks stop on the unmodified compact matcher.

Read-only diagnostic. Capture matcher return locals to avoid writing simulator
special cases into production. Geometry-oracle labels are read only AFTER
local observations, poses and the effective graph have been frozen.
"""
from collections import Counter,defaultdict
import argparse,json,sys
from pathlib import Path
from unittest.mock import patch
import cv2
from replay_part_links import load_inputs
from replay_compact_parts import augment
from score_rendezvous_registration import terminal_backend
from score_entities import load_cohort,uid
from collab_surface_boundaries import refine_surface_support
import collab_compact_links as head


def audit(d):
    b,frames,_=load_inputs(d)
    pred=augment(frames,transform=lambda f:refine_surface_support(f['rgb'],f['depth'],f['K'],f['surfaces'])[0])
    a=terminal_backend(b,pred,dict(b.config,rendezvous_registration=True,object_rgbd_certificates=True,compact_part_links=True))
    a._optimize()
    orig=head.compact_certificates;g={}
    def capture(*args,**kwargs):
        def trace(fr,ev,arg):
            if fr.f_code is orig.__code__:
                if ev=='call':fr.f_trace_lines=False
                if ev=='return':
                    for k in ('seen','captures','blocked','cost','ev','witness','winner','entities','result'):
                        g[k]=fr.f_locals[k]
                return trace
        old=sys.gettrace();sys.settrace(trace)
        try:return orig(*args,**kwargs)
        finally:sys.settrace(old)
    with patch.object(head,'compact_certificates',capture):a._update_entities()
    co=load_cohort(d,physical_surfaces=True,include_point_votes=True,predicted_surfaces={f['id']:f['surfaces'] for f in pred})
    owned=defaultdict(Counter)
    for r in co['rows']:
        e=r['raw_eid']
        if e is not None:owned[uid('entity',r['robot'],r['session'],e)].update(co['point_votes'][r['frame'],r['raw_sid']][0])
    targets=defaultdict(dict);results={}
    for u,v in owned.items():
        if v and v.most_common(1)[0][1]>=.8*sum(v.values()) and v.most_common(1)[0][0].startswith('tile_atrium/terracotta_'):
            ent=g['entities'].get(u)
            if ent:targets[v.most_common(1)[0][0]][u]=dict(robot=ent['robot_id'],local=ent['local_id'],
                eligible_captures=len(g['captures'].get(u,[])),already_linked=u in g['seen'],overlaps_linked=u in g['blocked'])
    for name,ents in targets.items():
        scores=[]
        for (u,v),cost in g['cost'].items():
            if u not in ents or v not in ents:continue
            edge=(u,v);ws=g['ev'].get(edge,[])
            scores.append(dict(ends=[ents[x]['local'] for x in edge],gate_candidates=cost,matches=len(ws),
                max_overlap=round(max([0.]+[w['overlap'] for w in ws]),3),independent=edge in g['witness'],
                mutual_win=all(g['winner'].get(x)==edge for x in edge)))
        results[name]=dict(local_tracks=list(ents.values()),pairs=scores)
    return dict(run=d.name,results=results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);cv2.setNumThreads(1)
    print(json.dumps(audit(p.parse_args().run.resolve()),indent=2))
