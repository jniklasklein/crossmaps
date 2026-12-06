"""Fixed-capture A/B: can an extra measured view rescue fragmented local IDs?

Offline only. Neither estimator sees a ground-truth pose, ID or visibility mask.
"""
import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from score_local_segmentation import replay_sources
from replay_part_links import load_inputs
from replay_part_groups import graph
from score_entities import load_cohort, BACKGROUND
from score_recorded_shared_ids import summarize
from score_rendezvous_registration import terminal_backend
from collab_compact_parts import CompactPartTracks
from collab_mask_tracks import _score


class MeasuredViewMemory(CompactPartTracks):
    """Keep two intermediate views; do not expand a track's birth footprint."""
    def __init__(self):
        super().__init__()
        self.views={}

    def _agreement(self,k,p):
        score=super()._agreement(k,p)
        first,last,*_=self.tracks[k]
        if (score>=.72 or np.linalg.norm(first.mid-p.mid)>.045+.25*min(first.radius,p.radius)
                or min(first.radius,p.radius)<.65*max(first.radius,p.radius)):
            return score
        recent=_score(last,p)
        if recent<.81:return score
        backup=max((_score(q,p) for q,_ in self.views.get(k,()) if q is not last and q is not first),default=0.)
        return max(score,min(recent,backup)) if backup>=.81 else score

    def observe(self,**kwargs):
        out=super().observe(**kwargs)
        self.views={k:v for k,v in self.views.items() if k in self.tracks}
        for k,(first,last,stamp,_) in self.tracks.items():
            if stamp!=kwargs['stamp_ns'] or last is first:continue
            bank=self.views.setdefault(k,[])
            if all(np.linalg.norm(self.pose[:3,3]-t[:3,3])>=.10 or self.pose[:3,2]@t[:3,2]<.98 for _,t in bank):
                bank.append((last,self.pose.copy()))
                if len(bank)>2:bank.pop(0)
        return out


def run(path,small_only=False):
    b,frames,_=load_inputs(path); results={}
    arms=[('small_continuation',lambda:CompactPartTracks(small_continuation=True))] if small_only else [
        ('control',CompactPartTracks),('extra_view',MeasuredViewMemory)]
    for name,tracker in arms:
        fs=replay_sources(frames,{'compact','boundaries','floor'},compact_tracker=tracker)
        arm=terminal_backend(b,fs,dict(b.config,structural_floor=True,compact_part_links=True,
                             object_rgbd_certificates=True,rendezvous_registration=True))
        arm._optimize();arm._update_entities()
        cohort=load_cohort(path,physical_surfaces=True,include_point_votes=True,
            predicted_surfaces={f['id']:f['surfaces'] for f in fs})
        score=summarize(cohort,graph(arm,path.name,name),arm.inferred_memberships,True)
        # A source owner gets one vote per distinct frame/target, not per pixel.
        by_owner=defaultdict(set);pot_ids=defaultdict(set);counts=Counter()
        for r in cohort['rows']:
            e=r['raw_eid']; label=r['truth']
            if not str(e).startswith('mask:part:') or label in (None,BACKGROUND) or label.startswith('architecture/'):continue
            key=(r['robot'],r['session'],e)
            by_owner[key].add((r['frame'],label))
            if '/terracotta_' in label:pot_ids[r['robot']+' '+label].add(e)
        for rows in by_owner.values():
            for (fa,la),(fb,lb) in combinations(sorted(rows),2):
                if fa==fb or not arm._distinct_views(arm.keyframes[fa],arm.keyframes[fb]):continue
                counts['same_object' if la==lb else 'different_objects']+=1
                if la!=lb and '/terracotta_' in la and '/terracotta_' in lb:counts['pot_swaps']+=1
        results[name]=dict(distinct_view_compact_owner_pairs=dict(counts),
            pot_owners={k:sorted(v) for k,v in sorted(pot_ids.items())},
            shared_furnishings=score['furnishings']['recovered_names'],wrong_shared=score['wrong_links'],
            unscored_shared=score['unscored_links'],mixed_shared=score['mixed_endpoint_links'])
    return dict(run=path.name,captures=len(frames),results=results)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('run',type=Path);cli.add_argument('--output',type=Path)
    cli.add_argument('--small-only',action='store_true',help='Score continuation-only partial masks on the same frozen control cohort')
    args=cli.parse_args()
    if args.output and ('.runtime' in args.output.resolve().parts or args.output.exists()):
        cli.error('Choose a new output path outside recordings')
    result=json.dumps(run(args.run.resolve(),args.small_only),indent=2,allow_nan=False)
    if args.output:
        with args.output.open('x') as dest:dest.write(result+'\n')
    else:print(result)
