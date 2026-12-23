"""Post-prediction audit: did new local measurements revisit the originally seen object?

Compare two *finished* local arms of the same chronological sensor replay.
The judge never seeds a label from a solo recall. Unknown initial labels stay
unknown; a generic structure hit is not proof of a physical instance.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from preassign_shared import clip_order
from score_entities import classify, surface_votes, uid
from score_preassignment_dense import local


def audit(clip, baseline, treatment, retained=None):
    manifest = json.loads((clip/'manifest.json').read_bytes())
    digest = hashlib.sha256((clip/'manifest.json').read_bytes()).hexdigest()
    for arm, expected in ((baseline, False), (treatment, True)):
        conf = json.loads((arm/'generation.json').read_bytes())
        if conf['manifest_sha256'] != digest or conf.get('measured_recall', False) != expected or not conf['joint_history']:
            raise ValueError('Need paired original contrast and measured-recall arms, identical source manifest')
    names = {int(k):v for k,v in manifest['evaluation']['instances'].items()}
    stride = manifest['evaluation']['stride']
    outcomes = Counter(); label_counts = Counter(); difference = Counter(); history = defaultdict(set)
    retention=Counter(); retained_names=defaultdict(set)
    for stamp, robot, rel in clip_order(manifest):
        with (np.load(clip/'evaluation'/rel, allow_pickle=False) as g,
              np.load(clip/rel, allow_pickle=False) as s,
              np.load(baseline/'shared_inputs'/rel, allow_pickle=False) as a,
              np.load(treatment/'shared_inputs'/rel, allow_pickle=False) as b):
            ma, mb = (json.loads(x['metadata'].item()) for x in (a,b))
            for key in ('sensor_sha256','session_id','calibration_id','stamp_ns','integration_allowed'):
                if ma.get(key) != mb.get(key):raise ValueError('Not a paired exposure')
            def rows(meta):
                byid = {r['local_id']:(r['entity_id'],i) for i,r in enumerate(meta['surfaces'])}
                if len(byid) != len(meta['surfaces']):raise ValueError('Duplicate surface ID')
                return byid
            left,right=rows(ma),rows(mb)
            fid=uid('keyframe',robot,ma['session_id'],ma['seq'])
            for l in set(left)-set(right):
                difference['removed_contrast' if str(left[l][0]).startswith('mask:part:contrast:') else 'removed_other']+=1
            for l in left.keys() & right.keys():
                if left[l][0] != right[l][0]:raise ValueError('Existing surface relabeled')
            if not any(str(e).startswith('mask:part:contrast:') for e,_ in [*left.values(),*right.values()]):
                continue
            labels,depth,K = g['labels'],s['depth'],s['K']
            def subject(data,idx):
                points=data[f's{idx}_points_camera']
                return classify(surface_votes(points,depth,K,labels,names,stride),len(points))
            for l in set(right)-set(left):
                eid,idx=right[l]
                if not str(eid).startswith('mask:part:contrast:'):
                    difference['added_other']+=1; continue
                difference['added_contrast']+=1
                old=history[(robot,mb['session_id'],eid)]; label,cls=subject(b,idx)
                if cls=='structure' and old:result='named_certificate_now_generic_structure'
                elif cls!='object':result='current_'+cls
                elif not old:result='no_prior_named_certificate'
                elif len(old)>1: result='ambiguous_certificate_history'
                elif label in old:result='same_prior_object';label_counts[label]+=1
                else:result='different_from_prior_object'
                outcomes[result]+=1
                if retained is not None:
                    retention['in_retained_capture' if fid in retained else 'not_in_retained_capture']+=1
                    if fid in retained and result=='same_prior_object':retained_names[label].add(robot)
            # Only actual contrast measurements exported in earlier exposures can
            # qualify as named certificates. Neither the new branch nor labels
            # that arrive in the future can make a match appear correct.
            for eid,idx in left.values():
                if str(eid).startswith('mask:part:contrast:'):
                    label,cls=subject(a,idx)
                    if cls=='object':history[(robot,ma['session_id'],eid)].add(label)
    return dict(manifest_sha256=digest,delta_exported_surfaces=dict(difference),added_certificate_judge=dict(outcomes),
                added_row_retention=(dict(counts=dict(retention),added_named_evidence_sources={
                    k:sorted(v) for k,v in sorted(retained_names.items())}) if retained is not None else None),
                matched_prior_object=dict(sorted(label_counts.items())))


def compact_local(result):
    return dict(views=result['by_class']['all'],neighbors=result['all_furnishing_image_neighbors']['global_views'],
                lifetime_pure_bilateral=len(result['lifetime_pure_repeatable_on_both']),
                lifetime_pure_distinct_pot_pairs=result['lifetime_pure_pot_pairs'])


def compare(clip,baseline,treatment,shared_score=None):
    retained=None
    if shared_score:
        graded=json.loads(shared_score.read_bytes())
        if graded['clip_manifest_sha256'] != hashlib.sha256((clip/'manifest.json').read_bytes()).hexdigest():
            raise ValueError('Different scored clip')
        retained=set(graded['retained_capture_ids'])
    report=audit(clip,baseline,treatment,retained)
    out=[]
    for arm in (baseline,treatment):
        d=local(clip,arm);out.append(d)
    report['local']={k:compact_local(d) for k,d in zip(('contrast','measured_recall'),out)}
    before,after=(d['all_object_views'] for d in out)
    report['delta_clean_object_views']={k:after[k]['clean_owned']-v['clean_owned'] for k,v in before.items()
                                       if after[k]['clean_owned'] != v['clean_owned']}
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('clip','original_contrast','measured_recall','output'):
        parser.add_argument(arg,type=Path)
    parser.add_argument('--treatment-shared-score',type=Path,help='Grade how many new measurements reached retained captures')
    args=parser.parse_args()
    result=compare(args.clip,args.original_contrast,args.measured_recall,args.treatment_shared_score)
    with args.output.open('x') as out:json.dump(result,out,indent=2,allow_nan=False)
