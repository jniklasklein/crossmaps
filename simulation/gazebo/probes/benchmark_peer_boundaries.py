"""Reproduce the two-rover boundary experiment and compactly compare its controls.

predict CLIP NATIVE LOCAL GEOMETRY RECEIPT NEW_WORK [--challenge] [--witness ...]
grade   CLIP WORK NEW_SCORE

Only 'grade' opens evaluation labels. Use separate new scratch directories per
cohort and verifier. The release guard is on *natural* recordings, never on a
deliberately corrupted target. There is no publishing path in this benchmark.
"""
import argparse
from collections import Counter
from pathlib import Path

import registered_object_support as reg
from peer_boundary_replay import predict,read


def matrix(challenge):
    for basis in ('ownership','masks'):
        for fault in (('none','under','over') if basis=='masks' and challenge else ('none',)):
            for ref in ('peer','local','sham'):yield basis,ref,fault


def generate(clip,native,local,geometry,receipt,work,challenge=False,witness='strict'):
    work.mkdir(parents=True,exist_ok=False)
    modes=[]
    for basis,ref,fault in matrix(challenge):
        arm=f'{basis}-{ref}-{fault}'
        predict(clip,native,local,geometry,receipt,basis,ref,work/arm,fault,witness)
        modes.append(arm)
    reg.save(work/'sealed.json',{k:reg.digest(work/k/'prediction.json') for k in modes})


def grade(clip,work,out):
    from grade_peer_boundaries import grade as judge
    seals=read(work/'sealed.json')
    # Fail before any evaluation if source bytes, kernel or control populations differ.
    preds={k:read(work/k/'prediction.json') for k in seals}
    for k,v in seals.items():
        if v!=reg.digest(work/k/'prediction.json'):raise ValueError('Unsealed prediction '+k)
    common=next(iter(preds.values()))
    for p in preds.values():
        if any(p[k]!=common[k] for k in ('geometry_sha256','source_hashes','sealed_local_receipt','targets','manifest_sha256','kernel_sha256','validator_sha256','runner_sha256')):
            raise ValueError('Mismatched control evidence or implementation')
        peer=preds['-'.join((p['basis'],'peer',p['challenge']))]
        if peer['target_files']!=p['target_files']:raise ValueError('Controls did not start with the same receiver evidence')
    rows={}
    for k,p in preds.items():
        result=work/k/'grade.json'
        if not result.exists():judge(clip,work/k,result)
        score=read(result)
        if score['prediction_sha256']!=seals[k]:raise ValueError('Stale grade')
        later=Counter(v for h in p['hypotheses'] for _,v in h['later'])
        rows[k]=dict(prediction_sha256=seals[k],detailed_grade_sha256=reg.digest(result),
            opportunities=len(p['directions']),unique_target_captures=len(p['targets']),eligible_targets=len(p['target_files']),
            proposed=dict(Counter(h['kind'] for h in p['hypotheses'])),states=dict(Counter(h['state'] for h in p['hypotheses'])),
            later_tests=later,applied=dict(Counter(h['kind'] for h in p['applied'])),funnel=p['stats'],
            proposal_kernel_ms=p['proposal_kernel_ms'],
            score={key:score[key] for key in ('metrics','counts','relation_counts','hypotheses')})
    reg.save(out,dict(method='Truth-blind registered peer boundary replay; unique target exposures, not published IDs. Counts across ownership/mask bases are not additive.',
        witness=common['witness'],geometry_mode=common.get('geometry_mode','terminal_direct_pairs'),
        manifest_sha256=common['manifest_sha256'],geometry_sha256=common['geometry_sha256'],
        source_hashes=common['source_hashes'],sealed_local_receipt=common['sealed_local_receipt'],
        kernel_sha256=common['kernel_sha256'],validator_sha256=common['validator_sha256'],runner_sha256=common['runner_sha256'],
        grader_sha256=reg.digest(Path(__file__).with_name('grade_peer_boundaries.py')),arms=rows))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='mode',required=True)
    p=sub.add_parser('predict')
    for n in ('clip','native','local','geometry','receipt','work'):p.add_argument(n,type=Path)
    p.add_argument('--challenge',action='store_true');p.add_argument('--witness',choices=('strict','measured'),default='strict')
    g=sub.add_parser('grade')
    for n in ('clip','work','out'):g.add_argument(n,type=Path)
    args=vars(parser.parse_args());{'predict':generate,'grade':grade}[args.pop('mode')](**args)
