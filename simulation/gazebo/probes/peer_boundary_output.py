"""Materialize a reversible *capture-local* boundary interpretation; no GT, grading or identity publication.

python peer_boundary_output.py PRED_DIR NEW_OUT [--expect-prediction-sha256 SHA]
Keep PRED_DIR: unchanged captures and original versions reference its sealed
targets. read_view(..., original=True) selects the original masks, including
for an edited target. The output contains no shared IDs or geometry requests.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

import numpy as np


def _sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical(row):return json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False)


def _relpath(rel):
    p=Path(rel)
    if p.is_absolute() or len(p.parts)!=2 or not re.fullmatch(r'[A-Za-z0-9_\-]+/[0-9]+\.npz',rel):
        raise ValueError('Unsafe capture key')
    return p


def _sealed(root,rel,digest):
    path=root/rel
    if root.resolve() not in path.resolve().parents or not re.fullmatch(r'[0-9a-f]{64}',digest) or _sha(path)!=digest:
        raise ValueError('Modified or missing sealed capture/evidence')
    return path


def _bank(path):
    with np.load(path,allow_pickle=False) as z:
        keys=tuple(map(str,z['keys']));bits=z['bits'];w=int(z['width'])
        if (len(set(keys))!=len(keys) or bits.ndim!=3 or bits.dtype!=np.uint8 or bits.shape[0]!=len(keys)
            or w<=0 or (w+7)//8!=bits.shape[-1] or bits.shape[1]*w>160000):raise ValueError('Invalid mask stack')
        masks=np.unpackbits(bits,axis=-1,count=w).astype(bool)
    return dict(zip(keys,masks)),masks.shape[1:]


def apply_edits(base,edits,*,key_factory=None):
    """Keep original split residual; join only visible bridge not claimed by another source."""
    out=dict(base);consumed=set();diag=Counter();new_idx=0
    def new(row,side):
        nonlocal new_idx
        new_idx+=1;key=key_factory(row,side) if key_factory else ('boundary_derived',new_idx)
        if key in out or key in base:raise ValueError('Derived key collision')
        return key
    for row,sides,bridge in edits:
        keys=tuple(row['target_keys']);kind=row['kind']
        if consumed.intersection(keys) or any(k not in base for k in keys):raise ValueError('Competing/missing selected edit')
        consumed.update(keys)
        if np.any(sides[0]&sides[1]):raise ValueError('Sides must be disjoint')
        if kind=='split' and len(keys)==1:
            m=out.pop(keys[0])
            if np.any((sides[0]|sides[1])&~m):raise ValueError('Split grew original')
            rem=m&~(sides[0]|sides[1]);diag['unresolved_split_sites']+=int(rem.sum())
            if rem.any():out[keys[0]]=rem
            for i,s in enumerate(sides):
                if s.any():out[new(row,i)]=s
        elif kind=='join' and len(keys)==2:
            a,b=(out.pop(k) for k in keys)
            if np.any(sides[0]&~a) or np.any(sides[1]&~b):raise ValueError('Join sides outside original fragments')
            extra=bridge&~(a|b)
            for k,m in base.items():
                if k not in keys:extra=extra&~m
            diag['added_visible_bridge_sites']+=int(extra.sum())
            out[new(row,0)]=a|b|extra
        else:raise ValueError('Unknown boundary edit')
    return out,diag


def materialize(pred,out,expected=None):
    pred=pred.resolve();out=out.resolve()
    if out.exists() or pred in out.parents or '.runtime' in out.parts:raise ValueError('Choose a new independent output')
    fp=pred/'prediction.json';source=_sha(fp)
    if expected is not None and source!=expected:raise ValueError('Unexpected prediction receipt')
    pr=json.loads(fp.read_bytes());probes=Path(__file__).resolve().parent
    if pr['runner_sha256']!=_sha(probes/'peer_boundary_replay.py') or pr['kernel_sha256']!=_sha(probes/'peer_boundary_geometry.py'):
        raise ValueError('Stale prediction code version; use matching replay and reader')
    witness=pr.get('witness','strict')
    validators={'strict':'peer_boundary_geometry.py','measured':'peer_boundary_witness.py'}
    if witness not in validators or pr.get('validator_sha256')!=_sha(probes/validators[witness]):
        raise ValueError('Unsealed later-view verifier')
    if not re.fullmatch(r'[0-9a-f]{64}',pr['manifest_sha256']):raise ValueError('Invalid clip scope')
    all_targets=set(pr['targets']);saved=set(pr['target_files'])
    if (len(all_targets)!=len(pr['targets']) or not saved<=all_targets or
        (pr['challenge']=='none' and all_targets!=saved)):raise ValueError('Unsealed target population')
    for t in all_targets:_relpath(t)
    rows=pr['hypotheses'];selected=pr['applied'];pending=defaultdict(list)
    if len({_canonical(r) for r in selected})!=len(selected) or any(r not in rows or r['state']!='confirmed' for r in selected):
        raise ValueError('Selection is not a confirmed proposal')
    chosen={_canonical(r) for r in selected};event_states=defaultdict(set)
    for r in rows:
        if r['target'] not in saved:raise ValueError('Unsealed proposal target')
        xyz_sig=r.get('witness_xyz_sha256','')
        if not re.fullmatch(r'[0-9a-f]{64}',xyz_sig):raise ValueError('Unsealed 3D witness')
        xyz_file=pred/'witnesses'/(xyz_sig+'.npy')
        if (pred/'witnesses').resolve() not in xyz_file.resolve().parents or not xyz_file.is_file():
            raise ValueError('Missing 3D witness')
        xyz=np.load(xyz_file,allow_pickle=False)
        if (xyz.ndim!=2 or xyz.shape[1]!=3 or xyz.dtype!=np.dtype('<f8') or not np.isfinite(xyz).all()
            or hashlib.sha256(xyz.tobytes()).hexdigest()!=xyz_sig):raise ValueError('Changed 3D witness')
        for key in ('peer','reference'):_relpath(r[key])
        states=[v for _,v in r['later']];decision='withdrawn' if 'contradicted' in states else 'confirmed' if 'confirmed' in states else 'pending'
        if decision!=r['state']:raise ValueError('State contradicts later evidence')
        for name,val in r['later']:
            later=_relpath(name);base=_relpath(r['target'])
            if later.parent!=base.parent or int(later.stem)<=max(int(base.stem),int(_relpath(r['peer']).stem)):
                raise ValueError('Evidence precedes proposal or belongs to another rover')
            if val not in ('not_independent','unobserved','ambiguous','confirmed','contradicted'):raise ValueError('Unknown later evidence')
        event_states[r['target'],r['kind'],tuple(sorted(r['target_keys']))].add(decision)
        pending[r['target']].append(r)
    if any('withdrawn' in event_states[r['target'],r['kind'],tuple(sorted(r['target_keys']))] for r in selected):
        raise ValueError('Selected hypothesis has contradictory later evidence')
    if {r['evidence_sha256'] for r in rows}!=set(pr['mask_files']):raise ValueError('Unsealed mask evidence bank')
    metadata={};writes={}
    for target in sorted(saved):
        rel=_relpath(target);ts=pr['target_files'][target]
        bank,shape=_bank(_sealed(pred/'targets',rel,ts));edits=[];origins=[]
        for row in pending[target]:
            sig=row['evidence_sha256']
            if not re.fullmatch(r'[0-9a-f]{64}',sig):raise ValueError('Invalid proposal key')
            f=_sealed(pred/'masks',sig+'.npz',pr['mask_files'][sig])
            with np.load(f,allow_pickle=False) as rec:before,sides,w=rec['before'],rec['sides'],rec['bridge']
            keys=row['target_keys'];kind=row['kind']
            if (kind not in ('split','join') or len(set(keys))!=len(keys) or len(keys)!=(1 if kind=='split' else 2) or
                before.dtype!=bool or sides.dtype!=bool or w.dtype!=bool or before.shape!=(len(keys),*shape)
                or sides.shape!=(2,*shape) or w.shape!=shape or any(k not in bank or not np.array_equal(bank[k],m) for k,m in zip(keys,before))):
                raise ValueError('Changed original masks or grid')
            h=hashlib.sha256()
            for x in (*before,*sides,w):h.update(np.ascontiguousarray(x,dtype=np.uint8).tobytes())
            if h.hexdigest()!=sig:raise ValueError('Invalid content key')
            if _canonical(row) in chosen:
                edits.append((row,sides,w));origins.append(dict(kind=kind,target_keys=keys,reference_capture=row['reference'],
                    registered_peer_capture=row['peer'],constraint=row['pair'],reference_keys=row['peer_keys'],
                    supporting_later_captures=[p for p,v in row['later'] if v=='confirmed'],
                    evidence_sha256=sig,witness_xyz_sha256=row['witness_xyz_sha256'],derived_keys=[]))
        origins_by_sig={d['evidence_sha256']:d for d in origins}
        def key_factory(row,i):
            sig=row['evidence_sha256'];value='view:'+pr['manifest_sha256']+':'+target+':'+sig+':'+str(i)
            origins_by_sig[sig]['derived_keys'].append(value);return value
        result,diag=apply_edits(bank,edits,key_factory=key_factory)
        metadata[target]=dict(original_sha256=ts,source_file='targets/'+target,edits=origins,counts=dict(diag))
        if edits:writes[target]=(result,shape)
    # Do not create output before every dependency/selected edit validates.
    out.mkdir(parents=True,exist_ok=False)
    for t,(bank,shape) in writes.items():
        file=out/'changed'/_relpath(t);file.parent.mkdir(exist_ok=True,parents=True)
        masks=np.array(list(bank.values()),dtype=bool).reshape((-1,*shape))
        with file.open('xb') as fd:np.savez_compressed(fd,keys=np.asarray(list(bank),dtype=str),
            bits=np.packbits(masks,axis=-1),width=shape[1])
        metadata[t].update(changed_file='changed/'+t,changed_sha256=_sha(file))
    result=dict(schema=1,scope='capture_local_boundary_interpretations_only',prediction_sha256=source,
        mode=dict(basis=pr['basis'],reference=pr['reference'],challenge=pr['challenge'],witness=witness,
                  geometry=pr.get('geometry_mode','terminal_direct_pairs')),validator_sha256=pr['validator_sha256'],
        source_manifest_sha256=pr['manifest_sha256'],materializer_sha256=_sha(Path(__file__)),
        changed_target_count=len(writes),targets=metadata,
        not_applicable_targets=sorted(all_targets-saved))
    with (out/'boundaries.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    return result


def read_view(pred,out,target,*,original=False,expected_output=None):
    """Read an original or derived stack with receipt and per-file integrity checks."""
    rel=_relpath(target);p=out/'boundaries.json'
    if expected_output is not None and _sha(p)!=expected_output:raise ValueError('Unexpected boundary receipt')
    artifact=json.loads(p.read_bytes());fp=pred/'prediction.json'
    if _sha(fp)!=artifact['prediction_sha256']:raise ValueError('Changed upstream prediction receipt')
    row=artifact['targets'][target];pr=json.loads(fp.read_bytes())
    if pr['target_files'][target]!=row['original_sha256']:raise ValueError('Changed original reference')
    base=_sealed(pred/'targets',rel,row['original_sha256'])
    path=base if original or 'changed_sha256' not in row else _sealed(out/'changed',rel,row['changed_sha256'])
    return _bank(path)[0]


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('prediction_dir',type=Path);p.add_argument('new_output',type=Path)
    p.add_argument('--expect-prediction-sha256',help='Externally pinned receipt digest')
    a=p.parse_args();res=materialize(a.prediction_dir,a.new_output,a.expect_prediction_sha256)
    print(f"{res['changed_target_count']}/{len(res['targets'])} capture-local corrections; originals retained")
