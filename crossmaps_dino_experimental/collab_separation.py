"""Read-only descriptor discrimination between achieved negative and shared-view holds.

No ROS, simulator side channel, event decisions, or estimator updates. Every
selected pair is evaluated by both current Backend scoring modes or neither.
"""
from collections import Counter
import math

import numpy as np

from collab_backend import Backend
from collab_benchmark import NEGATIVE_KINDS
from collab_retrieval import cue_strength


def bounded_indices(total, limit):
    """Midpoints of equal-width strata of lexicographical (A, B) index space."""
    if total <= limit:
        return range(total)
    return ((2*i+1)*total//(2*limit) for i in range(limit))


def distributions(vals):
    if not vals:
        return dict(n=0,p10=None,median=None,p90=None)
    p10, median, p90 = np.percentile(vals, [10,50,90]).tolist()
    return dict(n=len(vals),p10=p10,median=median,p90=p90)


def auc(pos,neg):
    """P(score of a positive > score of a negative) + 0.5*P(tie)."""
    if not pos or not neg:
        return None
    negatives = np.sort(neg)
    left,right = (np.searchsorted(negatives,pos,side=side) for side in ('left','right'))
    return float(np.mean((left+right)/(2*len(negatives))))


def score_separation(frames, windows, *, limit=256, descriptor_loader=None):
    """Score currently retained frames; lazy offline loader may return None for unavailable descriptors."""
    if type(limit) is not int or not 1<=limit<=2048:
        raise ValueError('Pair cap must be 1–2048 per labeled window')
    if not isinstance(windows,list) or not 1<=len(windows)<=32:
        raise ValueError('Invalid benchmark window list')
    groups, previous = [], -1
    for w in windows:
        lo,hi=w['start_ns'], w['end_ns']
        if (type(lo) is not int or type(hi) is not int or hi<lo or lo<previous or w['status']!='closed'):
            raise ValueError('Unclosed, overlapping or invalid observation windows')
        previous=hi
        if w['kind'] in (*NEGATIVE_KINDS,'rendezvous'):
            groups.append((w, {'rover_a':[], 'rover_b':[]}))
    if not (any(w['kind'] in NEGATIVE_KINDS for w,_ in groups) and any(w['kind']=='rendezvous' for w,_ in groups)):
        raise ValueError('Completed separate-room and rendezvous holds required')
    transit=0
    for frame in frames:
        robot=frame['robot_id']
        if robot not in ('rover_a','rover_b') or type(frame['stamp_ns']) is not int:
            raise ValueError('Unexpected benchmark frame identity or timestamp')
        for w, captures in groups:
            if w['start_ns']<=frame['stamp_ns']<=w['end_ns']:
                captures[robot].append(frame)
                break
        else:
            transit+=1
    models = {arm:Backend({'retrieval_mode':arm}) for arm in ('multicue','geometry')}
    vals={arm:{'alias_negative':[], 'rendezvous':[]} for arm in models}
    breakdown, flags, cache = [], [], {}
    memory = 0
    load = descriptor_loader if descriptor_loader is not None else lambda frame:frame
    effective_limit = min(limit,max(1,1024//len(groups)))
    for w, captures in groups:
        a,c = (sorted(captures[r],key=lambda m:(m['stamp_ns'],m['id'])) for r in ('rover_a','rover_b'))
        total=len(a)*len(c)
        sampled=common=0
        reasons,patterns=Counter(),Counter()
        for idx in bounded_indices(total,effective_limit):
            sampled+=1
            src, dst=a[idx//len(c)],c[idx%len(c)]
            if not src.get('feature_space_id') or src['feature_space_id']!=dst.get('feature_space_id'):
                reasons['feature_space_mismatch_or_unknown']+=1
                continue
            for meta in (src,dst):
                key=meta['id']
                if key not in cache:
                    cache[key]=load(meta)
                    if descriptor_loader is not None and cache[key] is not None:
                        entry=cache[key]
                        memory+=sum(v.nbytes for v in (entry['geometry_descriptor'],entry['global_descriptor'],
                                          *entry['_surface_features'].values()) if v is not None)
                        if memory>96*1024**2:
                            raise ValueError('Descriptor memory cap exceeded; try a lower pair cap')
            one,two=cache[src['id']],cache[dst['id']]
            if one is None or two is None:
                reasons['unreadable_descriptor_frame']+=1
                continue
            try:
                cues={arm:model._scores(one,two) for arm,model in models.items()}
            except ValueError:
                reasons['incompatible_descriptors']+=1
                continue
            if any(not v or not all(math.isfinite(x) for x in v.values()) for v in cues.values()):
                reasons['unscorable_in_at_least_one_arm']+=1
                continue
            for arm in models:
                vals[arm]['alias_negative' if w['kind'] in NEGATIVE_KINDS else 'rendezvous'].append(cue_strength(cues[arm]))
            patterns[','.join(sorted(cues['multicue']))]+=1
            common+=1
        observed={r:len(v) for r,v in captures.items()}
        if 'retained_captures' in w and observed!=w['retained_captures']:
            flags.append('Available captures differ from terminal report in '+w['id'])
        breakdown.append(dict(id=w['id'],kind=w['kind'],frames=observed,possible_pairs=total,
                              sampled=sampled,capped_out=total-sampled,scored_common=common,
                              unknown_pairs=dict(reasons),available_multicue_components=dict(patterns)))
    return dict(cap_per_window=effective_limit,frames_outside_scored_holds=transit,
                windows=breakdown,warnings=flags,scores={
                    arm:dict(aliases=distributions(d['alias_negative']),shared_views=distributions(d['rendezvous']),
                             auc=auc(d['rendezvous'],d['alias_negative'])) for arm,d in vals.items()},
                interpretation='Same deterministic cross-rover pairs scored by both current backend cue formulas. '
                'AUC measures separation between shared-view vs separate-room captures '
                '(ties count one half). Not query rank, general recall, latency, or a text-only effect; '
                'scene content, viewpoint and correlated repeated captures matter. No verification or schedule penalties.')
