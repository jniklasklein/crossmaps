"""Paired fixed-recording replay of local compact patch reacquisition."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path

from replay_part_links import load_inputs
from score_local_segmentation import replay_sources
from replay_part_groups import graph
from score_entities import load_cohort,score_cohort,uid,BACKGROUND
from score_recorded_shared_ids import summarize
from score_rendezvous_registration import terminal_backend
from collab_membership import retained_surfaces
from collab_compact_parts import compact_support
from collab_patch_reacquisition import ReacquiringCompactPartTracks
from collab_compact_parts import CompactPartTracks


def run(path):
    records={}; b,frames,_=load_inputs(path)
    class Paired(ReacquiringCompactPartTracks):
        def observe(self,**kw):
            previous=self.last
            incumbent=CompactPartTracks.observe(self,**kw);extra=[]
            if self.last==kw['stamp_ns'] and self.last!=previous and len(incumbent[0])<self.limit:
                extra,_=self.reacquire(kw,incumbent)
            records[kw['stamp_ns'],id(kw['bgr'])]=extra
            return incumbent
    base=replay_sources(frames,{'boundaries','compact','floor'},compact_tracker=Paired)
    treated=[];added=set()
    for f in base:
        add=records[f['stamp_ns'],id(f['rgb'])]
        add=[dict(r,points_camera=compact_support(r['points_camera'])) for r in add]
        ss=retained_surfaces([*f['surfaces'],*add])
        before={r['local_id'] for r in f['surfaces']}
        if not before.issubset({r['local_id'] for r in ss}) or len({r['local_id'] for r in ss})!=len(ss):
            raise AssertionError('Incumbent surface lost or duplicated')
        added.update((f['id'],r['local_id']) for r in ss if r['local_id'] not in before)
        treated.append(dict(f,surfaces=ss))
    # Freeze both prediction graphs before grading either.
    predictions={}
    for key,fs in [('control',base),('reacquisition',treated)]:
        arm=terminal_backend(b,fs,dict(b.config,structural_floor=True,compact_part_links=True,
                             object_rgbd_certificates=True,rendezvous_registration=True))
        arm._optimize();arm._update_entities()
        predictions[key]=(graph(arm,path.name,key),dict(arm.inferred_memberships))
    cohort=load_cohort(path,physical_surfaces=True,include_point_votes=True,
                        predicted_surfaces={f['id']:f['surfaces'] for f in treated})
    idx={f['id']:f for f in frames};all_rows=cohort['rows'];results={};prior=defaultdict(Counter)
    for name,(snap,ids) in predictions.items():
        rows=[r for r in all_rows if name!='control' or (r['frame'],r['raw_sid']) not in added]
        summary=summarize(dict(cohort,rows=rows),snap,ids,True)
        scored=score_cohort(dict(cohort,rows=rows),entity_ids=ids,identity_snapshot=snap)['collaborative']
        member_ids={uid('entity',r['robot'],r['session'],str(ids.get((r['frame'],r['raw_sid']),r['raw_eid']))):
                    (r['robot'],str(ids.get((r['frame'],r['raw_sid']),r['raw_eid']))) for r in rows}
        links={e['id']:e for e in snap['entity_links']}
        endpoints=defaultdict(list)
        for link in scored['link_results']:
            if link['outcome']=='correct':
                endpoints[link['truth'][0]].append([member_ids[m] for m in links[link['link']]['members']])
        observations=defaultdict(set);counts=Counter()
        for r in rows:
            if not str(r['raw_eid']).startswith('mask:part:'):continue
            label=r['truth']; key=(r['robot'],r['session'],r['raw_eid'])
            if label is not None and name=='control':prior[key][label]+=1
            if label is None or label==BACKGROUND or label.startswith('architecture/'):continue
            observations[key].add((r['frame'],label))
        for obs in observations.values():
            for (a,left),(c,right) in combinations(sorted(obs),2):
                if a==c or not b._distinct_views(idx[a],idx[c]):continue
                counts['same_object' if left==right else 'different_objects']+=1
        results[name]=dict(continuity=counts,endpoints=endpoints,**{k:summary[k] for k in ('furnishings','architecture','wrong_links','mixed_endpoint_links','unscored_links','effective_links')})
    cases=Counter();true_points=total_points=0;add_names=Counter();mixed=[];wrong=[];unknown=[]
    for r in all_rows:
        sk=(r['frame'],r['raw_sid'])
        if sk not in added:continue
        label=r['truth'];key=(r['robot'],r['session'],r['raw_eid'])
        known=prior.get(key,{}); expected=next(iter(known)) if len(known)==1 else None
        counts,_=cohort['point_votes'][sk]
        kind='no_unambiguous_reference' if expected is None else 'unscored' if label is None else 'agreement' if label==expected else 'conflict'
        cases[kind]+=1
        if expected is not None:
            true_points+=counts.get(expected,0);total_points+=sum(counts.values())
        row=dict(robot=r['robot'],seq=idx[r['frame']]['seq'],eid=r['raw_eid'],reference=expected,new_label=label,known_votes=counts)
        if kind=='conflict':wrong.append(row)
        if kind in ('no_unambiguous_reference','unscored'):unknown.append(row)
        if expected is not None and sum(counts.values()) and counts.get(expected,0)/sum(counts.values())<.8:
            mixed.append(row)
        if label is not None:add_names[label]+=1
    return dict(run=path.name,captures=len(frames),added_observations=len(added),added_grade=cases,
                added_labels=add_names,known_points_vs_unambiguous_incumbent=[true_points,total_points],
                wrong_additions=wrong,unresolved_additions=unknown,less_than_80pct_point_purity=mixed,arms=results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.output and (a.output.exists() or '.runtime' in a.output.resolve().parts):p.error('Choose a fresh report outside recordings')
    result=json.dumps(run(a.run),indent=2,allow_nan=False)
    if a.output:
        with a.output.open('x') as f:f.write(result+'\n')
    else: print(result)
