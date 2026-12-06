"""Research-only: does an owner proposal survive independent capture splits?

Keep the full mutually-nearest DINO+geometry candidate only if it is still
mutually nearest under all four combinations of even/odd per-rover capture
indices (each endpoint must still have >=2 captures per half). No production
owner/edge is revised. Split captures share terminal poses, so their errors
are not statistically independent, nor is this an online procedure.
"""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path

from compare_owner_cues import owners, predict, grade
from replay_part_links import load_inputs
from score_entities import BACKGROUND,load_cohort
from score_scene_graph import node_names,observation_votes


def split(frames):
    groups=[[],[]]; counts=Counter()
    for f in frames:
        src=f['robot_id'],f['session_id']
        groups[counts[src]%2].append(f);counts[src]+=1
    return groups


def consensus(complete,halves,left,right):
    all_edges=predict(complete[left],complete[right])[0]['geometry_dino']
    edges=set(all_edges)
    for a in halves:
        for b in halves:
            edges.intersection_update(predict(a[left],b[right])[0]['geometry_dino'])
    return all_edges,edges


def evaluate(folder):
    b,frames,_=load_inputs(folder)
    roster=owners(b,frames);left,right=sorted(roster)
    halves=[owners(b,fs) for fs in split(frames)]
    basic,agreed=consensus(roster,halves,left,right)
    # Labels opened only after both controls have been determined.
    cohort=load_cohort(folder,physical_surfaces=True,include_point_votes=True)
    observations=defaultdict(list)
    for row in observation_votes(cohort,frames).values():
        for m,n in node_names(row).items():observations[m].append(n)
    names={}
    for m,views in observations.items():
        votes=Counter(n for n in views if n is not None)
        if votes:
            n,c=votes.most_common(1)[0]
            if c>=2 and c>=.8*len(views):names[m]=n
    common=set.intersection(*(set().union(*vs.values()) for vs in cohort['visibility'].values()))-{BACKGROUND}
    snapshot=cohort['terminal_snapshot']
    if snapshot['run_id']!=folder.name or snapshot['sample']!='terminal':raise ValueError('Unexpected sample')
    # No new proposal at an occupied endpoint (including aliases in recorded
    # cross-source groups if an underlying accepted edge touches the group).
    group={m['id']:g['id'] for g in snapshot['global_entities'] for m in g['members']}
    native=set();active_groups=set()
    for e in snapshot['entity_links']:
        if len(e['members'])!=2 or not(e.get('state')=='accepted' and e.get('compatible_current') and e.get('alignment_valid') and e.get('active')):continue
        u,v=e['members']
        if u not in group or group[u]!=group.get(v):continue
        active_groups.add(group[u])
        if u not in roster[left]: u,v=v,u
        if u in roster[left] and v in roster[right]:native.add((u,v))
    occupied={m for m,g in group.items() if g in active_groups}
    extra={(u,v) for u,v in agreed if u not in occupied and v not in occupied}
    return dict(run=folder.name,cutoff=len(frames),policy_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        baseline_sha256=hashlib.sha256(Path(__file__).with_name('compare_owner_cues.py').read_bytes()).hexdigest(),
        scope='Terminal shadow only. Split observations share source poses and same map calibration. Local labels are not whole-object voxel purity.',
        all_proposals=grade(basic,names,common),repeatable_all_four_splits=grade(agreed,names,common),
        recorded_direct=grade(native,names,common),repeatable_unused_only=grade(extra,names,common),
        coexistence_shadow=grade(native|extra,names,common))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path);parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    s=json.dumps(evaluate(args.run.resolve()),sort_keys=True,indent=2,allow_nan=False)+'\n'
    if args.output:
        with args.output.open('x') as out:out.write(s)
    else: print(s,end='')
