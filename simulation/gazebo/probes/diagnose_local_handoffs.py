"""Audit lost local identities between two noninterleaved observing episodes.

Run on immutable, previously captured maze keyframes. This is a local-only
upper-bound diagnostic, not a way to assign IDs: names are available only to
the grader. Predictor inputs use each source's original odometry and RGB-D.
"""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from replay_part_links import load_inputs
from score_entities import BACKGROUND, load_cohort, uid
from score_scene_graph import node_names, observation_votes
from collab_furnishing_aliases import (_coherent, _frame_measurements, _witness_bank, _witnesses)
from collab_compact_links import _candidate, _match


def disjoint_episodes(left, right):
    """Unobserved simultaneously is not enough: reject interleaved tracks and ties."""
    return max(left) < min(right) or max(right) < min(left)


def named(observations):
    """At least two same-name votes, >=80% of *all* source capture votes."""
    counts=Counter(x for x in observations if x not in (None,BACKGROUND))
    if counts:
        name,n=counts.most_common(1)[0]
        if n>=2 and n>=.8*len(observations):return name
    return None


def measure(frames):
    sessions=defaultdict(list)
    for f in frames:sessions[(f['robot_id'],f['session_id'])].append(f)
    rows=[]; by_source={}
    for (r,s),fs in sessions.items():
        seen=defaultdict(list); tracks=defaultdict(list); spaces=defaultdict(set)
        for f in fs:
            ids,obs=_frame_measurements(f)
            for u in ids:
                seen[u].append(f['stamp_ns']);spaces[u].add(f['feature_space_id'])
            for u,o in obs.items():tracks[u].append(o)
        eligible={k:vs for k,vs in tracks.items() if len(vs)==len(seen[k]) and len(vs)>=2
                  and len(spaces[k])==1 and _coherent(vs)}
        by_source[r,s]=dict(seen=seen,eligible=set(eligible),measured={k:len(v) for k,v in tracks.items()})
        centers={u:np.median([o['center'] for o in vs],axis=0) for u,vs in eligible.items()}
        for u,v in combinations(sorted(eligible),2):
            if spaces[u]!=spaces[v] or not disjoint_episodes(seen[u],seen[v]):continue
            if np.linalg.norm(centers[u]-centers[v])>.20:continue
            left,right=(_witness_bank(eligible[k]) for k in (u,v))
            broad=[(a,b) for a in left for b in right if _candidate(a,b)]
            hits=[h for a,b in broad if (h:=_match(a,b)) is not None]
            strong=[h for h in hits if min(h['coverages'])>=.58 and max(h['coverages'])>=.75 and h['dino']>=.82]
            full=_witnesses(left,right) if strong else None
            stage=('two_independent_views' if full else 'strong_without_second_view' if strong else
                   'weak_depth_or_appearance' if hits else 'no_depth_support' if broad else 'no_broad_match')
            rows.append(dict(robot=r,session=s,ids=[u,v],stage=stage,native=u.isdecimal() and v.isdecimal()))
    return by_source,rows


def evaluate(path):
    path=Path(path).resolve()
    _,frames,_=load_inputs(path)
    roster,rows=measure(frames)
    # Freeze all outputs before consulting the independent object labels.
    c=load_cohort(path,physical_surfaces=True,include_point_votes=True)
    samples=observation_votes(c,frames)
    observations=defaultdict(list)
    for f in frames:
        for m,n in node_names(samples.get(f['id'],{})).items():observations[m].append(n)
    stages=defaultdict(Counter);eligible_stages=defaultdict(Counter)
    stable={u:n for u,vs in observations.items() if (n:=named(vs))}
    for row in rows:
        labels=[stable.get(uid('entity',row['robot'],row['session'],k)) for k in row['ids']]
        status=('ungraded' if None in labels else 'different' if len(set(labels))!=1 else
                'same_architecture' if labels[0].startswith('architecture/') else 'same_furnishing')
        row.update(labels=labels,judgment=status)
        stages[row['stage']][status]+=1
        if row['native']:eligible_stages[row['stage']][status]+=1
    # The denominator is all successive observations of EACH named furnishing
    # under two local IDs, not pairs selected on passing our geometry.
    totals=Counter(); details=[]
    frame_index={f['id']:(f['robot_id'],f['session_id']) for f in frames}
    for (robot,session),data in roster.items():
        by_member={uid('entity',robot,session,u):u for u in data['seen']}
        last={}
        for f in frames:
            if frame_index[f['id']]!=(robot,session):continue
            cur=defaultdict(set)
            for m,name in node_names(samples.get(f['id'],{})).items():
                if m in by_member and m in stable and name==stable[m] and name in c['visibility'][robot][f['id']]:
                    cur[name].add(by_member[m])
            for name,ids in cur.items():
                if name.startswith('architecture/'):continue
                if name in last:
                    prior_fid,prior=last[name]
                    totals['successive_owned_observations']+=1
                    if ids.isdisjoint(prior):
                        options=[(a,b) for a in prior for b in ids]
                        dis=[(a,b) for a,b in options if disjoint_episodes(data['seen'][a],data['seen'][b])]
                        good=[(a,b) for a,b in dis if {a,b}<=data['eligible']]
                        inspected=[x for x in rows if x['robot']==robot and x['session']==session and
                                   any(set(x['ids'])=={a,b} for a,b in good)]
                        stage=('interleaved' if not dis else 'no_complete_coherent_compact_tracks' if not good else
                               'centers_or_space' if not inspected else max((x['stage'] for x in inspected),key=[
                               'no_broad_match','no_depth_support','weak_depth_or_appearance','strong_without_second_view','two_independent_views'].index))
                        totals[stage]+=1
                        details.append(dict(robot=robot,instance=name,from_frame=prior_fid,to_frame=f['id'],
                                            old=sorted(prior),new=sorted(ids),stop=stage))
                last[name]=(f['id'],ids)
    return dict(schema=1,run=path.name,captures=len(frames),
                scope='Native and supplemental raw source-local owners. Terminal lifetime labels; no shared decisions or ground-truth poses in predictor. Noninterleaved handoffs only. Ungraded is not correct.',
                stage_judgments=dict(stages),native_only_stage_judgments=dict(eligible_stages),
                furnishing_switch_funnel=totals,disjoint_switches=details,
                strongest=[r for r in rows if r['stage'] in ('two_independent_views','strong_without_second_view')])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('run',type=Path);cli.add_argument('--output',type=Path)
    args=cli.parse_args()
    if args.output and '.runtime' in args.output.resolve().parts:cli.error('Output must be outside recording storage')
    result=evaluate(args.run)
    if args.output:
        with args.output.open('x') as out:json.dump(result,out,indent=2,allow_nan=False);out.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('disjoint_switches','strongest')},indent=2))
