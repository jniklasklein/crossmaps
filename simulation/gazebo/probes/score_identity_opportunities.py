"""Time from bilateral visibility to two actual matching whole-ID observations.

Evaluation only: never inject object names into a prediction or replace a
missing at-capture owner ledger with terminal groups.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from score_scene_graph import node_names, observation_votes, validated_scene_history


def score(events):
    """Input: ordered (receipt seconds, robot, visible, segment names, samples, owner deltas).

    Measure when the same still-active shared label has actually been *seen*
    by each robot, not when the coordinator might infer an unobserved label.
    """
    sources=set(); latest=-math.inf
    views=defaultdict(dict); segments=defaultdict(set); owners=defaultdict(set)
    groups={}; prior=defaultdict(lambda: defaultdict(set)); recognized={}
    for stamp,robot,visible,seg,samples,changes in events:
        if not math.isfinite(stamp) or stamp<latest:
            raise ValueError('Invalid or reordered retained capture receipt')
        latest=stamp; sources.add(robot)
        for name in visible:views[name].setdefault(robot,stamp)
        for name in visible.intersection(seg):segments[name].add(robot)
        for name in visible.intersection(node_names(samples).values()):owners[name].add(robot)
        for member,group in changes:
            previous=groups.get(member)
            if previous and previous!=group:prior.pop(previous,None)
            if group is None:groups.pop(member,None)
            else:groups[member]=group
        for group,name in node_names(samples,groups).items():
            if name not in visible:continue
            prior[group][name].add(robot)
            if len(prior[group][name])==2:recognized.setdefault(name,stamp)
    if len(sources)!=2:raise ValueError('Expected two independent source robots')
    rows=[]
    for name,by_rover in sorted(views.items()):
        if set(by_rover)!=sources:continue
        opportunity=max(by_rover.values())
        rows.append(dict(instance=name,role='architecture' if name.startswith('architecture/') else 'furnishing',
            jointly_segmented=segments[name]==sources,jointly_owned=owners[name]==sources,
            followup_s=round(latest-opportunity,3),first_matching_id_s=(
                round(recognized[name]-opportunity,3) if name in recognized else None)))
    def summarize(rows):
        delays=[r['first_matching_id_s'] for r in rows if r['first_matching_id_s'] is not None]
        return dict(visible_on_both=len(rows),classified_segment_on_both=sum(r['jointly_segmented'] for r in rows),
                    classified_local_owner_on_both=sum(r['jointly_owned'] for r in rows),
                    correct_shared_id_seen_on_both=len(delays),not_observed_before_cutoff=len(rows)-len(delays),
                    median_s_among_successes_only=median(delays) if delays else None,
                    at_30s=dict(success=sum(r['followup_s']>=30 and r['first_matching_id_s'] is not None
                                            and r['first_matching_id_s']<=30 for r in rows),
                                observable=sum(r['followup_s']>=30 for r in rows)))
    return dict(all=summarize(rows),furnishings=summarize([r for r in rows if r['role']=='furnishing']),
                architecture=summarize([r for r in rows if r['role']=='architecture']),instances=rows)


def evaluate(path):
    from collab_replay_cutoff import NAME
    from replay_part_links import load_inputs
    from score_entities import load_cohort
    frozen=json.loads((path/'probe-keyframe-truth.json').read_bytes())
    content=(path/NAME).read_bytes()
    digest=hashlib.sha256(content).hexdigest()
    if digest!=frozen.get('estimator_cutoff_sha256'):raise ValueError('Estimator cutoff hash mismatch')
    _,frames,_=load_inputs(path)
    steps,reason=validated_scene_history(json.loads(content),path.name,[f['id'] for f in frames])
    if steps is None:raise ValueError('Actual scene history unavailable: '+str(reason))
    cohort=load_cohort(path,physical_surfaces=True,include_point_votes=True)
    samples=observation_votes(cohort,frames);segs=defaultdict(set)
    for row in cohort['rows']:segs[row['frame']].add(row['truth'])
    result=score((f['received_monotonic'],f['robot_id'],cohort['visibility'][f['robot_id']][fid],
                  segs[fid],samples.get(fid,{}),changes) for f,(fid,changes) in zip(frames,steps))
    return dict(schema=1,run_id=path.name,estimator_cutoff_sha256=digest,retained_captures=len(frames),
                clock='seconds of coordinator receipt time on retained captures; not inference latency',
                scope='First matching whole-ID observation on both cameras within the same unrevoked group history. Does not require recognition to persist; excludes patch IDs.',
                **result)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--output',type=Path)
    a=p.parse_args();report=json.dumps(evaluate(a.run.resolve()),indent=2,allow_nan=False)+'\n'
    if a.output:
        with a.output.open('x') as out:out.write(report)
    else:print(report,end='')
