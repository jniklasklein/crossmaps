"""Chronological candidate audit on terminal direct camera constraints, not online matching.

predict reads only frozen estimated/sensor/owner evidence. grade opens Gazebo labels
after predictions from both arms have been written. Never publishes identities.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

import registered_object_support as reg


def read(path):
    return json.loads(path.read_bytes())


def stamps(row):
    return tuple(int(Path(p).stem) for p in row['paths'])


def separate(x,y):
    return all(a!=b for a,b in zip(x['paths'],y['paths'])) and any(
        reg.different(a,b) for a,b in zip(x['poses'],y['poses']))


def outcome(e, pair):
    a,b=e
    left,right=pair['votes']
    if left.get(a)==b and right.get(b)==a:
        return 'reciprocal_same'
    if ((a in left and left[a]!=b) or (b in right and right[b]!=a)):
        return 'different_vote'
    return 'no_reciprocal_support'


def chronological(rows):
    """Freeze first qualifying two supports, then test *all* eligible later pairs."""
    earlier=defaultdict(list); frozen={}
    ordered=sorted(rows,key=lambda r:(max(stamps(r)),min(stamps(r)),r['paths']))
    for row in ordered:
        f,rev=row['votes']
        for a,b in sorted(f.items()):
            edge=(a,b)
            if rev.get(b)!=a or edge in frozen:
                continue
            x=next((x for x in earlier[edge] if separate(x,row)),None)
            if x is None:
                earlier[edge].append(row)
            else:
                frozen[edge]=(x,row)
    candidates=[]
    for edge,(x,y) in sorted(frozen.items()):
        limit=tuple(map(max,zip(stamps(x),stamps(y))))
        tests=[]
        for row in ordered:
            if (not all(a>b for a,b in zip(stamps(row),limit))
                    or not separate(x,row) or not separate(y,row)):
                continue
            tests.append(dict(paths=row['paths'],prediction=outcome(edge,row)))
        candidates.append(dict(edge=edge,training=[x['paths'],y['paths']],tests=tests))
    return candidates


def bank(clip, root, manifest, arm, receipt):
    paths=[v['path'] for rows in manifest['robots'].values() for v in rows]
    files={p:reg.digest(root/'rasters'/p) for p in paths}
    sha=reg.aggregate(manifest,files)
    if sha!=receipt['input_output']['rasters' if arm=='native' else 'output']['ordered_content_sha256']:
        raise ValueError(f'{arm} ownership bank differs from frozen maze')
    return sha


def direct_rows(clip,root,transforms):
    cache=lru_cache(None)(lambda rel:reg.load(clip,root,rel))
    rows=[]; seen=set()
    for constraint in transforms['terminal_direct_pairs']:
        a,b=constraint['source'],constraint['target']
        T=np.asarray(constraint['T'],float)
        if a.split('/')[0]=='rover_b':
            a,b=b,a
            T=np.linalg.inv(T)
        if not (a.startswith('rover_a/') and b.startswith('rover_b/')) or (a,b) in seen:
            raise ValueError('Unexpected or duplicated direct pair')
        seen.add((a,b))
        p,q=cache(a),cache(b)
        def named(p,q,T):
            return {reg.local_name(i,p[1]):reg.local_name(j,q[1]) for i,j in reg.directed(p,q,T).items()}
        rows.append(dict(paths=[a,b],poses=[p[-1],q[-1]],votes=[named(p,q,T),named(q,p,np.linalg.inv(T))]))
    return rows


def predict(clip,native,recovery,transforms,reference,out):
    m=read(clip/'manifest.json'); t=read(transforms)
    local=read(reference)['routes']['full_maze']['receipt']
    if reg.digest(clip/'manifest.json')!=t['manifest_sha256'] or t['manifest_sha256']!=local['manifest_sha256']:
        raise ValueError('Clip mismatch')
    if t['native_packet_sha256']!=local['input_output']['shared_inputs']['ordered_content_sha256']:
        raise ValueError('Different frozen inputs for geometry')
    files={v['path']:reg.digest(clip/v['path']) for rows in m['robots'].values() for v in rows}
    sensors=reg.aggregate(m,files)
    if sensors!=local['input_output']['sensors']['ordered_content_sha256']:
        raise ValueError('Sensor bank mismatch')
    arms={}
    for key,root in [('native',native),('recovered',recovery)]:
        sha=bank(clip,root,m,key,local)
        arms[key]=dict(rasters_sha256=sha,candidates=chronological(direct_rows(clip,root,t)))
    reg.save(out,dict(manifest_sha256=t['manifest_sha256'],sensors_sha256=sensors,
                 transforms_sha256=reg.digest(transforms),reference_sha256=reg.digest(reference),
                 registered_code_sha256=reg.digest(Path(reg.__file__)),probe_sha256=reg.digest(Path(__file__)),
                 camera_pairs=len(t['terminal_direct_pairs']),arms=arms))


def endpoint(labels,owners,palette,identity):
    """Only confidently owned pixels; generic structure competes in the purity denominator."""
    if palette:
        try: slot=palette.index(identity)+1
        except ValueError:return None,'absent'
    else:
        try: slot=int(identity)
        except ValueError:return None,'absent'
    z=labels[owners==slot]
    if not z.size:return None,'absent'
    counts=Counter(map(int,z[z>=0]))
    if counts:
        idx,n=counts.most_common(1)[0]
        if idx>0 and n>=12 and n>=.8*sum(counts.values()):
            return idx,'named'
    return None,'impure_or_insufficient'


def judge(target,truth,ownership,support):
    if target is None:return 'no_unique_training_truth'
    if min(support)<12:return 'target_below_visibility_threshold'
    if any(v is not None and v!=target for v in truth):return 'visible_id_on_wrong_object'
    if 'absent' in ownership:return 'visible_missing_frozen_local_id'
    if tuple(truth)!=(target,target):return 'visible_uncertain_local_id'
    return 'visible_both_ids_correct'


def grade(clip,native,recovery,prediction,reference,out):
    p=read(prediction); m=read(clip/'manifest.json'); local=read(reference)['routes']['full_maze']['receipt']
    if (p['manifest_sha256']!=reg.digest(clip/'manifest.json') or p['reference_sha256']!=reg.digest(reference)
            or p['registered_code_sha256']!=reg.digest(Path(reg.__file__)) or p['probe_sha256']!=reg.digest(Path(__file__))):
        raise ValueError('Different frozen protocol')
    names={int(k):v for k,v in m['evaluation']['instances'].items()}
    arms={}; gt_hashes={}
    for key,root in [('native',native),('recovered',recovery)]:
        arm=p['arms'][key]
        if bank(clip,root,m,key,local)!=arm['rasters_sha256']:raise ValueError('Prediction changed')
        @lru_cache(None)
        def snap(path):
            gt=clip/'evaluation'/path; gt_hashes[path]=reg.digest(gt)
            with np.load(gt,allow_pickle=False) as g,np.load(root/'rasters'/path,allow_pickle=False) as r:
                return g['labels'],r['owners'],r['local_ids'].tolist()
        def sample(paths,edge):
            return [endpoint(*snap(path),obj) for path,obj in zip(paths,edge)]
        totals=Counter(); cross=defaultdict(Counter); results=[]
        for cand in arm['candidates']:
            edge=cand['edge']; training=[v for paths in cand['training'] for v,_ in sample(paths,edge)]
            same=all(x==training[0] for x in training)
            target=training[0] if same else None
            conf=len({k for k in training if k is not None})>1
            counts=Counter(); cross_one=defaultdict(Counter)
            for test in cand['tests']:
                paths=test['paths']
                obs=sample(paths,edge); truth,ownership=zip(*obs)
                support=[int(np.count_nonzero(snap(path)[0]==target)) if target is not None else 0 for path in paths]
                category=judge(target,truth,ownership,support); alg=test['prediction']
                counts[alg]+=1; totals[alg]+=1;cross_one[category][alg]+=1;cross[category][alg]+=1
            results.append(dict(edge=edge,training=cand['training'],training_target=names.get(target),
                                training_judgment='conflict' if conf else 'agree' if target is not None else 'ambiguous',
                                future_pairs=len(cand['tests']),outcomes=dict(counts),judge_by_outcome=dict(cross_one)))
        arms[key]=dict(proposals=len(results),proposals_with_future_pairs=sum(i['future_pairs']>0 for i in results),
                      eligible_future_tests=sum(totals.values()),outcomes=dict(totals),judge_by_outcome=dict(cross),
                      rasters_sha256=arm['rasters_sha256'],candidates=results)
    reg.save(out,dict(schema=1,method='Offline chronology within fixed terminal direct geometry; never an online detector or ID publisher.',
          prediction_sha256=reg.digest(prediction),**{k:v for k,v in p.items() if k!='arms'},arms=arms,
          evaluated_labels_sha256=hashlib.sha256(json.dumps(gt_hashes,sort_keys=True).encode()).hexdigest(),
          notes=['Each proposal freezes at the first two disjoint reciprocal pairs with a distinct estimated viewpoint on at least one rover; no final-graph object uniqueness filter.',
                 'All later direct pairs with both capture stamps greater and distinct viewpoint vs each training pair enter, including zero-return pairs. Counts are candidate × camera pair; test pairs need not be independent of each other.',
                 'Judge labels a training target only if all four frozen local masks independently support the same non-generic instance at >=80% known-site purity and >=12 sites. Visibility means >=12 label sites in both future cameras, not guaranteed mutual surface overlap. A different vote need not denote different physical objects.',
                 'A target below threshold in either camera is not a negative association. Zero eligible pairs is not evidence that a proposal failed.']))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    for name,args in [('predict','clip native recovery transforms reference out'),('grade','clip native recovery prediction reference out')]:
        cmd=sub.add_parser(name)
        for arg in args.split():cmd.add_argument(arg,type=Path)
    ns=vars(parser.parse_args());{'predict':predict,'grade':grade}[ns.pop('action')](**ns)
