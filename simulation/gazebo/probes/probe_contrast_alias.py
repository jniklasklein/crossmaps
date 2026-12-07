"""Replay-only direct reversible aliases between contrast tracklets. No GT
enters propose(); no native or shared IDs changed. Post-hoc scorer, including
switch-pair co-presence, runs only after all proposed camera maps are written.
"""
import argparse,json,sys
from itertools import combinations
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'crossmaps_dino_experimental'))
from collab_contrast_witness import Region,_score,_regions,_depth_gap


def propose(clip,arm,out):
    manifest=json.loads((clip/'manifest.json').read_bytes());out.mkdir(exist_ok=False)
    if '.runtime' in out.resolve().parts:raise ValueError('Scratch only')
    seen_together={};events=Counter()
    for r,rows in manifest['robots'].items():
        old={};links={};apart=set()
        for row in rows:
            p=row['path'];t=int(row['stamp_ns']);current={}
            with np.load(arm/'shared_inputs'/p,allow_pickle=False) as d:
                f=json.loads(d['metadata'].item());T=d['T_local_camera']
                for i,s in enumerate(f['surfaces']):
                    name=s.get('entity_id')
                    if not str(name).startswith('mask:part:contrast:'):continue
                    xyz=d[f's{i}_points_camera'];xyz=np.ascontiguousarray(xyz@T[:3,:3].T+T[:3,3],np.float32)
                    span=float(np.linalg.norm(np.ptp(np.percentile(xyz,[5,95],axis=0),axis=0)))
                    current[name]=Region(np.median(xyz,axis=0),xyz,span,d[f's{i}_dino'])
            apart.update(tuple(sorted(pair)) for pair in combinations(current,2))
            # A new contradictory view can break a previous alias. Never use
            # the last predicted owner image as further evidence.
            for a,b in list(links.items()):
                if tuple(sorted((a,b))) in apart:
                    del links[a];events['retracted_copresence']+=1
            pairs=[]
            for a,reg in current.items():
                if a in links or a in links.values():continue
                for b,data in old.items():
                    if b in current or b in links or b in links.values() or tuple(sorted((a,b))) in apart:continue
                    if old.get(a,[None,None,t])[2]<=data[2] or not 0<t-data[3]<=4e9:continue
                    val=min(_score(reg,data[0]),_score(reg,data[1]))
                    if val>=.55:pairs.append((val,a,b))
            for val,a,b in sorted(pairs,reverse=True):
                if val<.68 or a in links or b in links.values():continue
                rivals=[v for v,x,y in pairs if (x==a or y==b) and (x,y)!=(a,b)]
                if val-max([0.,*rivals])>=.075:
                    links[a]=b;events['links_created']+=1
            use={}
            for a,reg in current.items():
                if a in links:
                    b=links[a]
                    if min(_score(reg,old[b][0]),_score(reg,old[b][1]))>=.62:use[a]=b
                if a not in old:old[a]=[reg,reg,t,t]
                else:old[a][1],old[a][3]=reg,t
            events['capture_aliases']+=len(use)
            path=arm/'rasters'/p
            if not path.exists():continue
            with np.load(path,allow_pickle=False) as d:data={k:d[k] for k in d.files}
            data['local_ids']=np.asarray([use.get(k,k) for k in data['local_ids']],dtype=str)
            target=out/'rasters'/p;target.parent.mkdir(exist_ok=True,parents=True)
            with target.open('xb') as fd:np.savez_compressed(fd,**data)
        seen_together[r]=apart
    return events,seen_together


def run(clip,stock,arm,out):
    from paired_witness_transitions import audit
    from score_preassignment_dense import local
    activity,co=propose(clip,arm,out)
    before=audit(clip,stock,arm);after=audit(clip,stock,out)
    changed=audit(clip,arm,out);before_cases=before['every_treatment_switch_or_previous_stability_loss']
    statuses=Counter()
    for event in before_cases:
        if event['stock_state']=='missing' and event['treatment_state']=='switch':
            pair=tuple(sorted(event['treatment_owners']))
            if not all(name.startswith('mask:part:contrast:') for name in pair):continue
            statuses['seen_together' if pair in co[event['robot']] else 'never_coemitted']+=1
    keys=lambda d:{k:v for k,v in d.items() if not k.startswith('every')}
    grade=local(clip,out)
    return dict(causal_activity=activity,original_new_contrast_switch_events=statuses,
                against_stock=keys(after),against_contrast=keys(changed),clean_views=grade['by_class']['all'],
                neighbor=grade['neighbor'],stable_separate=grade['lifetime_pure_pot_pairs'])


def exact_openings(clip,stock,arm,previous_audit):
    """Evaluator-only: for previously identified switches, ask whether the two
    tracklets ever satisfied the *specific* production negative-witness test,
    not just whether both appeared somewhere in the same picture. Recreate
    original proposal interiors from frozen native masks and local DINO tokens.
    """
    m=json.loads((clip/'manifest.json').read_bytes());pairs=defaultdict(Counter)
    for e in previous_audit['every_treatment_switch_or_previous_stability_loss']:
        p=tuple(sorted(e['treatment_owners']))
        if e['stock_state']=='missing' and e['treatment_state']=='switch' and all(k.startswith('mask:part:contrast:') for k in p):
            pairs[e['robot']][p]+=1
    out=Counter()
    for r,targets in pairs.items():
        co=set();edge=set()
        for row in m['robots'][r]:
            p=row['path']
            with np.load(arm/'shared_inputs'/p,allow_pickle=False) as d:
                f=json.loads(d['metadata'].item());indices={s['entity_id']:i for i,s in enumerate(f['surfaces'])}
                pending=[t for t in targets if t[0] in indices and t[1] in indices and t not in edge]
                if not pending:continue
                co.update(pending); T=d['T_local_camera'];K=d['K']
                xyz={k:d[f's{indices[k]}_points_camera'] for k in set().union(*pending)}
            with np.load(clip/p,allow_pickle=False) as d:depth=d['depth']
            with np.load(stock/'proposals'/p,allow_pickle=False) as d:
                masks=np.unpackbits(d['bits'],axis=-1,count=int(d['width'])).astype(bool);step=int(d['step'])
            with np.load(stock.parent/'features'/p,allow_pickle=False) as d:dense=dict(features=d['tokens'],meta=json.loads(str(d['meta'])))
            regions,z=_regions(depth,K,T,masks,dense,step)
            items={k:next(row for row in regions if np.array_equal(row[2],v)) for k,v in xyz.items()}
            for a,b in pending:
                _,ma,_,pa,ra=items[a];_,mb,_,pb,rb=items[b]
                delta=float(np.linalg.norm(ra.center-rb.center))
                if (.38*min(ra.span,rb.span)<delta<min(.65,.12+1.6*max(ra.span,rb.span))
                    and not np.any(ma&mb) and _depth_gap(pa,pb,z)):edge.add((a,b))
        for pair,n in targets.items():
            state='pair_specific_depth_opening' if pair in edge else ('coemitted_no_pair_opening' if pair in co else 'never_coemitted')
            out[state]+=n
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('clip',type=Path);p.add_argument('stock_arm',type=Path)
    p.add_argument('frozen_arm',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    result=run(a.clip,a.stock_arm,a.frozen_arm,a.out)
    from paired_witness_transitions import audit
    result['switch_event_pair_specific_negative']=exact_openings(a.clip,a.stock_arm,a.frozen_arm,
        audit(a.clip,a.stock_arm,a.frozen_arm))
    with (a.out/'audit.json').open('x') as out:json.dump(result,out,indent=2,allow_nan=False)
