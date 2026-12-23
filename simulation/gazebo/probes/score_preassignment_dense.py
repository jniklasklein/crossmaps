"""Blind, post-inference camera-ID judge for the pre-assignment A/B.

An unowned pot is not a successful separation. Report opportunity counts, the
purity of claimed owners and switches on consecutive observations of each
physical instance; never compare a rover's numeric local IDs to another's.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from compare_warp_camera_ids import assess,decode
from compare_dense_frame_warp import quantiles


def neighbor_views(gt, info, clean, names):
    """Once per touching pair per image. Does not imply physical 3-D contact."""
    valid={i for i in info if not names[i].startswith('architecture/')}
    if len(valid)<2:return {}
    pairs=set()
    for a,b in ((gt[:-1],gt[1:]),(gt[:,:-1],gt[:,1:])):
        edge=(a>0)&(b>0)&(a!=b)
        if not edge.any(): continue
        x,y=a[edge].astype(np.int64),b[edge].astype(np.int64)
        scale=max(names)+1
        pairs.update(divmod(int(k),scale) for k in np.unique(np.minimum(x,y)*scale+np.maximum(x,y)))
    result={}
    for a,b in pairs:
        if a not in valid or b not in valid:continue
        left,right=info[a]['owner'],info[b]['owner']
        state=('missing_dominant_owner' if not (left and right) else 'same_dominant_owner' if left==right
               else 'clean_separate' if clean[a] and clean[b] else 'distinct_but_impure')
        result[tuple(sorted((names[a],names[b])))]=state
    return result


def neighbor_summary(by_pair):
    from whole_route_scorecard import zone
    by_zone=defaultdict(Counter)
    def summary(c):
        n=sum(c.values())
        return dict(pair_views=n,**{k:c[k] for k in ('clean_separate','same_dominant_owner','distinct_but_impure',
                                                     'missing_dominant_owner')},clean_separation_rate=c['clean_separate']/n if n else None)
    for names,c in by_pair.items():
        by_zone[' + '.join(sorted(set(map(zone,names))))].update(c)
    return dict(scope='Distinct eligible furnishings (each >=12 known GT grid sites) whose GT masks share a horizontal/vertical boundary between neighboring samples. One count per unordered pair, per camera exposure. Screen adjacency/occlusion, not a 3-D contact test.',
                global_views=summary(sum(by_pair.values(),Counter())),distinct_true_pairs=len(by_pair),
                macro_pair_clean_separation=(sum(c['clean_separate']/sum(c.values()) for c in by_pair.values())/len(by_pair)
                                              if by_pair else None),
                by_object_zone={z:summary(c) for z,c in sorted(by_zone.items())},
                by_object_pair=[dict(objects=list(ns),**summary(c)) for ns,c in sorted(by_pair.items())])


def local(clip, arm, neighbor_prefix='tile_atrium/terracotta_'):
    m=json.loads((clip/'manifest.json').read_bytes())
    names={int(k):v for k,v in m['evaluation']['instances'].items()}
    pots={k for k,v in names.items() if v.startswith(neighbor_prefix)}
    ds=Counter(); mixing=Counter(); named=defaultdict(Counter); classes=defaultdict(Counter)
    owner_vis=defaultdict(Counter);frame_rows=[];lifetime=defaultdict(Counter);touching=defaultdict(Counter)
    for r,rows in sorted(m['robots'].items()):
        table={}; prior={};last_stamp=-1; last_clean={}
        for row in rows:
            stamp=int(row['stamp_ns'])
            if stamp<=last_stamp:raise ValueError('Unordered capture')
            last_stamp=stamp
            with np.load(clip/'evaluation'/row['path'],allow_pickle=False) as g:gt=g['labels']
            path=arm/'rasters'/r/f'{stamp}.npz'
            if path.exists():
                with np.load(path,allow_pickle=False) as d:
                    if int(d['stamp_ns'])!=stamp:raise ValueError('Wrong prediction stamp')
                    pred=decode(d['owners'],d['local_ids'],table)
                    if 'measured_ids' in d:
                        z=np.full(gt.size,-1,np.int32)
                        z[d['measured_ix']]=d['measured_ids']  # numeric E+1; 0 unowned; -1 no unique site
                        sites=z.reshape(gt.shape)
                        for label in np.unique(pred[(pred>0)&np.isin(gt,list(pots))]):
                            eid=next((k for k,v in table.items() if v==label),None)
                            if not eid or not eid.isdecimal():continue
                            support=sorted(((int((gt[pred==label]==idx).sum()),idx) for idx in pots),reverse=True)
                            if len([n for n,_ in support if n>=6])<2:continue
                            minor=(pred==label)&np.isin(gt,[idx for n,idx in support[1:] if n])
                            vals=sites[minor]; expected=int(eid)+1
                            mixing.update(projected_minority=len(vals),same_native_numeric_owner=int((vals==expected).sum()),
                                          other_numeric_owner=int(((vals>0)&(vals!=expected)).sum()),
                                          unowned_numeric_measurement=int((vals==0).sum()),
                                          no_unique_exported_measurement=int((vals<0).sum()))
                        # Independent exact-site judge, not restricted to any existing display spill.
                        for owner in np.unique(sites[(sites>0)&np.isin(gt,list(pots))]):
                            counts=sorted((int(((sites==owner)&(gt==p)).sum()) for p in pots),reverse=True)
                            if len([n for n in counts if n>=3])>=2:
                                mixing.update(mixed_numeric_owner_occurrences=1,numeric_minority_sites=sum(counts[1:]))
            else:pred=np.zeros_like(gt,dtype=np.int32);ds['missing_rasters']+=1
            scored=(gt>=0)
            info,diag=assess(pred,gt,pots); ds.update(diag)
            slots={v:k for k,v in table.items()}
            kept=scored&(pred>0)
            scale=max(names)+1
            packed,counts=np.unique(pred[kept].astype(np.int64)*scale+gt[kept],return_counts=True)
            for key,count in zip(packed,counts):
                sid,label=divmod(int(key),scale)
                lifetime[r,slots[sid]][label]+=int(count)
            now={}; visible_pots={}
            for idx,v in info.items():
                owner=v['owner']; accepted=0
                if owner:
                    mask=(pred==owner)&scored
                    exact=int(np.sum(mask&(gt==idx)))/max(1,int(mask.sum()))
                    # Including generic structure in the denominator avoids an
                    # ID on the crate incidentally covering a visible pot.
                    if exact>=.8: accepted=owner
                now[idx]=accepted
                counts=Counter(visible_frames=1,dominant=int(bool(owner)),clean_owned=int(bool(accepted)),
                               one_to_one_iou_sum=v['iou'],iou50=int(v['iou']>=.5))
                if idx in prior:
                    p=prior[idx]
                    counts.update(adjacent_visible=1,both_clean=int(bool(p and accepted)),
                                  same_clean=int(bool(p and p==accepted)),
                                  clean_switches=int(bool(p and accepted and p!=accepted)))
                if accepted and not prior.get(idx) and idx in last_clean:
                    counts.update(reacquisitions_after_missing=1,
                                  reacquired_same_id=int(last_clean[idx]==accepted),
                                  reacquired_different_id=int(last_clean[idx]!=accepted))
                if accepted:last_clean[idx]=accepted
                if accepted:owner_vis[r,names[idx]][slots[accepted]]+=1
                if idx in pots:visible_pots[idx]=accepted
                named[names[idx]].update(counts)
                classes['all'].update(counts)
                classes['furnishings' if not names[idx].startswith('architecture/') else 'architecture'].update(counts)
            for pair,state in neighbor_views(gt,info,now,names).items(): touching[pair][state]+=1
            pp=list(visible_pots.values())
            n_pairs=len(pp)*(len(pp)-1)//2
            pairs=[(p,q) for i,p in enumerate(pp) for q in pp[:i]]
            ds.update(clean_pair_opportunities=n_pairs,clean_distinct_pairs=sum(bool(p and q and p!=q) for p,q in pairs),
                      clean_joined_pairs=sum(bool(p and q and p==q) for p,q in pairs))
            frame_rows.append(dict(robot=r,ns=stamp,pots={names[i]:slots.get(e) for i,e in visible_pots.items()}))
            prior=now
    room=neighbor_prefix.split('/')[0]+'/'
    names_focus={k:dict(v) for k,v in named.items() if k.startswith(room)}
    # Repeatability is rover-local; E7 on A has no implied connection to E7 on B.
    robots=sorted(m['robots'])
    clean_repeat={name:{r:sorted(owner for owner,count in owner_vis[r,name].items() if count>=2)
                        for r in robots} for name in sorted(named)}
    bilateral=[n for n,ids in clean_repeat.items() if all(ids.values())]
    inv={n:i for i,n in names.items()}
    # A short, locally pure glimpse on different physical objects at different
    # times is not a stable ID. Estimate this post hoc, never feed GT to the mapper.
    strict={n:{r:[e for e in ids[r] if lifetime[r,e][inv[n]]>=.8*sum(lifetime[r,e].values())]
               for r in robots} for n,ids in clean_repeat.items()}
    series=Counter()
    for f in frame_rows:
        p=list(f['pots'])
        for i,n in enumerate(p):
            for other in p[:i]:
                a,b=(f['pots'][k] for k in (n,other))
                series.update(visible_pot_pairs=1,distinct_and_lifetime_pure=int(
                    a in strict[n][f['robot']] and b in strict[other][f['robot']] and a!=b))
    # Keep the older neighbor micro-test for regression, but never use a
    # room prefix to select objects for the whole-route camera-ID score.
    from whole_route_scorecard import zone
    zone_views=defaultdict(Counter)
    for n,counts in named.items():
        zone_views[zone(n)].update(counts)
    return dict(by_class={k:dict(v) for k,v in classes.items()},
                all_furnishing_image_neighbors=neighbor_summary(touching),
                by_object_zone={z:dict(counts) for z,counts in sorted(zone_views.items())},
                all_object_views={k:dict(v) for k,v in sorted(named.items())},focus=names_focus,
                repeatable_clean_local_on_both=bilateral,repeatable_source_ids={
                    n:ids for n,ids in clean_repeat.items() if n in names_focus},
                lifetime_pure_repeatable_on_both=[n for n,ids in strict.items() if all(ids.values())],
                lifetime_pure_pot_pairs=series,lifetime_pure_source_ids={n:ids for n,ids in strict.items() if n in names_focus},
                posthoc_clean_owner_histories={r:{n:dict(c) for (robot,n),c in owner_vis.items()
                     if robot==r and n in names_focus} for r in sorted(m['robots'])},
                neighbor=ds,measured_vs_projected_neighbor_mixing=mixing,identifiable_pots_per_frame=frame_rows)


def owner_checksum(root,clip_manifest):
    h=hashlib.sha256()
    for r,rows in sorted(clip_manifest['robots'].items()):
        for x in rows:
            p=root/'rasters'/r/f"{x['stamp_ns']}.npz"
            h.update(x['path'].encode()+b'\0')
            if not p.exists():h.update(b'missing');continue
            with np.load(p,allow_pickle=False) as d:
                h.update(d['owners'].tobytes());h.update(d['local_ids'].tobytes())
    return h.hexdigest()


def report(clip,work,mode='paired'):
    if mode in ('fine','veto','footprint'):return report_resolution_or_veto(clip,work,mode)
    rec=json.loads((work/'record.json').read_bytes())
    pair=json.loads((work/f'{mode}.json').read_bytes())
    if rec['input_sha256']!=pair['input_sha256'] or rec['config_sha256']!=pair['config_sha256']:raise ValueError('Unpaired inputs')
    m=json.loads((clip/'manifest.json').read_bytes())
    arm={'paired':('replay_control','warp'),'birth':('birth_only','warp_birth')}[mode]
    result={name:local(clip,work/name) for name in arm}
    checksums={name:owner_checksum(work/name,m) for name in dict.fromkeys(('control','replay_control',*arm))}
    same=checksums['replay_control']==checksums['control']
    raw=[];cached=[];treated=[];delta=[];combined=[];direct=[];record_n={k:Counter() for k in arm}
    baseline=json.loads((work/'paired.json').read_bytes())['frames'] if mode=='birth' else pair['frames']
    if len(baseline)!=len(pair['frames']):raise ValueError('Supplement cohort changed')
    if len(rec['frames'])!=len(pair['frames']):raise ValueError('Unpaired frames')
    for a,b,base in zip(rec['frames'],pair['frames'],baseline):
        if any((a['robot'],a['stamp_ns'])!=(r['robot'],r['stamp_ns']) for r in (b,base)):
            raise ValueError('Unpaired frame timestamps')
        n=a['control']['ms'];c=b[arm[0]]['ms'];t=b[arm[1]]['ms']
        raw.append(n);cached.append(c);treated.append(t);delta.append(t-c)
        combined.append(n+t-base['replay_control']['ms'])
        direct.append(sum(b[arm[1]].get('preassign_stage_ms',{}).values()))
        for name in arm:
            record_n[name].update({k:v for k,v in b[name]['diag'].items() if isinstance(v,(int,float)) and not isinstance(v,bool)})
    return dict(schema=1,mode=mode,arm_order=arm,clip=clip.name,manifest_sha256=rec['manifest_sha256'],config_sha256=rec['config_sha256'],
                sensor_sha256=hashlib.sha256(''.join(rec['input_sha256']).encode()).hexdigest(),
                n_frames=len(raw),arms=result,raster_sha256=checksums,
                record_vs_cold_cached_control_equal=same,warp_diagnostics_sum=record_n[arm[1]],
                diagnostics_by_arm=record_n,
                latency_ms=dict(record_full=quantiles(raw),cached_control=quantiles(cached),
                                cached_warp=quantiles(treated),paired_difference=quantiles(delta),
                                estimated_full_with_warp=quantiles(combined),direct_warp_stages=quantiles(direct)),
                timing='Offline sequential, alternating cached-arm work order by camera index. Identical read-only neural outputs; delta excludes model loading, decoding and archive export. estimated_full_with_warp re-adds per-frame delta to the separately timed real native service. Not live camera latency.',
                judge='Positive camera owners only. Visible if >=12 GT stride-4 pixels; dominant >=6 sites, >=20% of target and >=60% claimed pixels. Clean additionally requires >=80% of claimed owner on the true target among known pixels incl generic background. Missing covered by opportunity denominators. GT used only after prediction.')


def report_resolution_or_veto(clip,work,mode):
    p=json.loads((work/f'{mode}.json').read_bytes())
    base=json.loads((work/'paired.json').read_bytes());raw=json.loads((work/'record.json').read_bytes())
    keys=lambda d:(d['config_sha256'],d['manifest_sha256'],d['input_sha256'],[(r['robot'],r['stamp_ns']) for r in d['frames']])
    if keys(p)!=keys(base) or keys(p)!=keys(raw):raise ValueError('Different frozen cohort')
    names={'fine':('coarse_control','fine_control','fine_warp'),'veto':('replay_control','warp_birth_veto'),
           'footprint':('replay_control','warp_footprint')}[mode]
    results={name:local(clip,work/name) for name in names}
    checks={name:owner_checksum(work/name,json.loads((clip/'manifest.json').read_bytes())) for name in names}
    timing={}; voxel={}; ds={};totals={}
    for arm in names:
        rows=[f.get(arm,ref.get(arm)) for f,ref in zip(p['frames'],base['frames'])]
        if any(s is None for s in rows):raise ValueError('Missing arm')
        # Resolution can materially change mapping work; compare concurrent cold
        # arms with same stages rather than subtracting a different trial.
        compare=[f['coarse_control'] for f in p['frames']] if mode=='fine' else [f['replay_control'] for f in base['frames']]
        times=np.array([s['ms'] for s in rows]); delta=times-np.array([s['ms'] for s in compare])
        estimated=delta+np.array([s['control']['ms'] for s in raw['frames']])
        timing[arm]=dict(cached_mapping=quantiles(times),paired_delta_vs_15cm=quantiles(delta),
                         estimated_whole_pipeline=quantiles(estimated),
                         direct_stage_ms=quantiles([sum(s.get('preassign_stage_ms',{}).values()) for s in rows]))
        totals[arm]={r:sum(s['accepted'] for s,f in zip(rows,p['frames']) if f['robot']==r) for r in ('rover_a','rover_b')}
        if mode=='fine':
            voxel[arm]={f['robot']:s['voxel_memory'] for f,s in zip(p['frames'],rows)}
        diag=Counter()
        for s in rows:diag.update({k:v for k,v in s['diag'].items() if isinstance(v,(float,int)) and not isinstance(v,bool)})
        ds[arm]=diag
    return dict(schema=1,mode=mode,config_sha256=p['config_sha256'],manifest_sha256=p['manifest_sha256'],
                arms=results,raster_sha256=checks,timings=timing,final_voxel_memory=voxel,
                diagnostics=ds,accepted=totals,frames=len(p['frames']),
                scope='Capture-time fresh local maps; identical cached frontend. Estimated whole-pipeline times re-add paired local differences to recorded native inference per frame. Cell counts describe map growth, not process RSS.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('clip',type=Path);p.add_argument('work',type=Path);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--mode',choices=('paired','birth','fine','veto','footprint'),default='paired')
    args=p.parse_args()
    data=report(args.clip,args.work,args.mode)
    with args.out.open('x') as out:json.dump(data,out,allow_nan=False,indent=2)
