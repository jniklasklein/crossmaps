"""Causal replay of a strictly local, read-only parent-ID layer.

The candidate sees the frozen local mapper's real captured inputs. No Gazebo
label or world pose is opened until grading. Never modify a source recording
or send a parent ID to the cross-rover matcher.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'crossmaps_dino_experimental'))
from preassign_shared import clip_order, load_capture
from compare_warp_camera_ids import assess, decode
from score_preassignment_dense import local, neighbor_views


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def remap_positive(raw, ids, aliases, masks=None):
    """Canonicalize eligible positive child labels; never paint missing or uncertain sites."""
    raw = np.asarray(raw)
    if not aliases:
        return raw, tuple(ids)
    pos = raw > 0
    names = list(map(str, ids))
    if not names:
        names = [str(n) for n in range(1, int(np.abs(raw).max(initial=0)) + 1)]
    slots = {name: n for n, name in enumerate(names, 1)}
    out = raw.astype(np.int32, copy=True)
    for slot in np.unique(raw[pos]):
        child = names[slot - 1]
        if child not in aliases or (masks is not None and child not in masks): continue
        parent = aliases[child]
        apply = raw == slot
        if masks is not None:
            mask = np.asarray(masks[child])
            if mask.shape != raw.shape or mask.dtype != bool:
                raise ValueError('Mismatch in measured parent evidence mask')
            apply &= mask
        if not np.any(apply): continue
        if parent not in slots:
            names.append(parent)
            slots[parent] = len(names)
        out[apply] = slots[parent]
    return out, tuple(names)


def predict(clip, native, control, out, arms, reference=None):
    from collab_local_parents import LocalPartParents
    manifest = json.loads((clip/'manifest.json').read_bytes())
    frozen = json.loads((native/'record.json').read_bytes())
    if digest(clip/'manifest.json') != frozen['manifest_sha256']:
        raise ValueError('Different source clip and perception recording')
    if out.exists() or '.runtime' in out.resolve().parts:
        raise ValueError('Provide a NEW scratch output directory outside .runtime')
    order = clip_order(manifest)
    if len(order) != len(frozen['input_sha256']):
        raise ValueError('Incomplete perception recording')
    out.mkdir(parents=True)
    states = {name: {} for name in arms}
    journals, costs = defaultdict(list), defaultdict(list)
    digests = {key: hashlib.sha256() for key in ('shared_inputs','rasters','proposals','sensors')}
    inputs = Counter()
    for i, (t, r, p) in enumerate(order):
        source = clip/p
        sha = digest(source)
        if sha != frozen['input_sha256'][i]:
            raise ValueError('Camera or estimated pose changed')
        fpath = control/'shared_inputs'/p
        sources = {'sensors':source, 'shared_inputs':fpath}
        with np.load(source, allow_pickle=False) as sensor:
            f = load_capture(control/'shared_inputs', r, t, sensor)
        key = (r, f['session_id'])
        for name in arms:
            if key not in states[name]:
                states[name][key] = LocalPartParents(confidence=name in ('weighted','depth_weighted'),
                    render_scope=('history' if name=='history' else 'depth' if name.startswith('depth') else 'measured'))
        if f['integration_allowed']:
            sources.update(rasters=control/'rasters'/p, proposals=native/'control/proposals'/p)
            with np.load(sources['rasters'], allow_pickle=False) as orig, np.load(sources['proposals'], allow_pickle=False) as bank:
                if int(orig['stamp_ns']) != t or int(bank['stamp_ns']) != t: raise ValueError('Wrong prediction stamp')
                step = int(bank['step'])
                masks = np.unpackbits(bank['bits'][:96], axis=-1, count=int(bank['width'])).astype(bool)
                raw, ids = orig['owners'], tuple(map(str, orig['local_ids']))
            for name in arms:
                state = states[name][key]
                start = time.perf_counter()
                aliases = state.observe(stamp=t, depth=f['depth'], K=f['K'], pose=f['T_local_camera'],
                    owners=raw, local_ids=ids, masks=masks, step=step, calibration=f['calibration_id'], surfaces=f['surfaces'])
                pred, palette = remap_positive(raw, ids, aliases, None if name=='history' else state.alias_masks)
                costs[name].append((time.perf_counter() - start) * 1000)
                if not np.array_equal(pred[raw<=0],raw[raw<=0]) or np.any((pred>0)!=(raw>0)):
                    raise AssertionError('Changed measurement coverage or painted uncertainty')
                journals[name].append(dict(stamp=t, robot=r, aliases=aliases, diagnostics=state.diagnostics.copy()))
                dst = out/name/'rasters'/p
                dst.parent.mkdir(parents=True, exist_ok=True)
                with dst.open('xb') as fd:
                    np.savez_compressed(fd, owners=pred, local_ids=np.asarray(palette,str), stamp_ns=t)
        else:
            for name in arms: states[name][key].reset_continuity()
        for k, path in sources.items():
            digests[k].update(bytes.fromhex(sha if k=='sensors' else digest(path))); inputs[k] += 1
    receipts = {k:dict(identical_npz=inputs[k], ordered_content_sha256=h.hexdigest()) for k,h in digests.items()}
    if reference:
        previous = json.loads(reference.read_bytes())['local_input_separation']
        for k in ('shared_inputs','rasters'):
            if previous[k] != receipts[k]: raise ValueError('Different '+k+' than the published baseline')
    receipts['manifest_sha256'] = frozen['manifest_sha256']
    outputs = {}
    for name in arms:
        (out/name/'journal.json').write_text(json.dumps(journals[name], allow_nan=False))
        outputs[name]=hashlib.sha256()
        for _,_,p in order:
            path=out/name/'rasters'/p
            if path.exists(): outputs[name].update(bytes.fromhex(digest(path)))
    stats = {k:dict(n=len(v),mean_ms=float(np.mean(v)),p50_ms=float(np.median(v)),
                   p95_ms=float(np.percentile(v,95)), max_ms=max(v)) for k,v in costs.items()}
    (out/'receipt.json').write_text(json.dumps(dict(inputs=receipts,timings=stats,
        output_ordered_raster_sha256={k:h.hexdigest() for k,h in outputs.items()}), indent=2))


def moved(a,b):
    dt = np.linalg.norm(a[:3,3] - b[:3,3])
    rad = np.arccos(np.clip((np.trace(a[:3,:3].T @ b[:3,:3])-1)/2, -1, 1))
    return dt >= .12 or np.degrees(rad) >= 6


def view_score(clip, arms):
    """Pair *independently of ownership*, using GT camera pose only for grading."""
    manifest = json.loads((clip/'manifest.json').read_bytes())
    names={int(k):v for k,v in manifest['evaluation']['instances'].items()}
    pots={i for i,n in names.items() if n.startswith('tile_atrium/terracotta_')}
    switches, ids, object_c, joins=defaultdict(Counter),defaultdict(dict),defaultdict(Counter),defaultdict(Counter)
    examples=defaultdict(list); switched_sources=defaultdict(set); changes=defaultdict(list)
    sources=defaultdict(lambda:defaultdict(set))
    for robot, frames in sorted(manifest['robots'].items()):
        anchors={}; previous={}
        for seq, frame in enumerate(frames):
            rel=frame['path']
            with np.load(clip/'evaluation'/rel, allow_pickle=False) as g:
                gt, pose=g['labels'], g['T_world_camera']
            current, neighbors={},{}
            for name, arm in arms.items():
                path=arm/'rasters'/rel
                table=ids[robot,name]
                if path.exists():
                    with np.load(path,allow_pickle=False) as a: pred=decode(a['owners'],a['local_ids'],table)
                else: pred=np.zeros_like(gt,dtype=np.int32)
                info,_=assess(pred,gt,pots)
                nonvoid=(gt>=0)
                clean={i:v['owner'] if v['owner'] and np.count_nonzero((pred==v['owner'])&(gt==i))>=
                       .8*np.count_nonzero((pred==v['owner'])&nonvoid) else 0 for i,v in info.items()}
                reverse={n:k for k,n in table.items()}
                current[name]={i:reverse[v] if v else None for i,v in clean.items()}
                for i, label in current[name].items():
                    if label: sources[name,robot,label][names[i]].add(seq)
                neighbors[name]=neighbor_views(gt,info,clean,names)
            for name in arms:
                if name=='control': continue
                for pair, before in neighbors['control'].items():
                    after=neighbors[name][pair]
                    joins[name][before+' -> '+after]+=1
                    if before!=after and (after=='same_dominant_owner' or before=='same_dominant_owner'):
                        examples[name].append(dict(robot=robot,stamp_ns=frame['stamp_ns'],objects=list(pair),was=before,now=after))
            for i in current['control']:
                now={name:current[name][i] for name in arms}
                def pair(kind, before, previous_ns):
                    states={}
                    for name, old in before.items():
                        new=now[name]
                        outcome=('unscored_ownership' if not (old and new) else
                                 'same_clean_id' if old==new else 'different_clean_id')
                        switches[name,kind][outcome]+=1
                        object_c[name,kind,names[i]][outcome]+=1
                        if kind=='changed_view' and outcome=='different_clean_id':
                            switched_sources[name].add((robot,names[i]))
                        states[name]=outcome
                    for name,state in states.items():
                        if kind=='changed_view' and state!=states['control']:
                            changes[name].append(dict(robot=robot,object=names[i],previous_stamp_ns=previous_ns,
                                current_stamp_ns=frame['stamp_ns'],control=[before['control'],now['control']],
                                parent=[before[name],now[name]],was=states['control'],now=state))
                if i not in anchors:
                    anchors[i]=(pose,now,frame['stamp_ns'])
                elif moved(anchors[i][0],pose):
                    pair('changed_view',anchors[i][1],anchors[i][2]); anchors[i]=(pose,now,frame['stamp_ns'])
                if i in previous:
                    j,old_pose,old,old_ns=previous[i]
                    if seq>j+1: pair('reappearance',old,old_ns)
                    elif not moved(old_pose,pose): pair('near_stationary',old,old_ns)
                previous[i]=(seq,pose,now,frame['stamp_ns'])
    out={}
    for name in arms:
        mixed=[dict(robot=r,owner=o,objects={label:len(seqs) for label,seqs in sorted(e.items()) if len(seqs)>=2})
               for (a,r,o),e in sources.items() if a==name and sum(len(s)>=2 for s in e.values())>1]
        out[name]=dict(transitions={k:dict(v,total=sum(v.values())) for (a,k),v in switches.items() if a==name},
            by_object_changed_view={n:dict(c) for (a,k,n),c in object_c.items() if a==name and k=='changed_view'},
            different_clean_id_changed_view_rover_objects=sorted(map(list,switched_sources[name])),
            changed_view_transitions_differing_from_control=changes[name],
            owners_clean_on_multiple_objects_twice=mixed,
            neighbor_state_changes=dict(joins[name]),new_or_repaired_neighbor_joins=examples[name])
    return out


def grade(clip, control, out, arms, dst):
    paths={'control':control,**{a:out/a for a in arms}}
    views=view_score(clip,paths)
    report={'schema':1,'inputs_and_cost':json.loads((out/'receipt.json').read_bytes()) if arms else {},'arms':{}}
    for arm,path in paths.items():
        s=local(clip,path)
        report['arms'][arm]=dict(by_class=s['by_class'],clean_lifetime_repeatable_bilateral=s['lifetime_pure_repeatable_on_both'],
            named_views=s['all_object_views'],touching_furnishings=s['all_furnishing_image_neighbors']['global_views'],
            pot_pairs=s['lifetime_pure_pot_pairs'],neighbor=s['neighbor'],**views[arm])
        if arm!='control':
            journal=json.loads((out/arm/'journal.json').read_bytes())
            summary=Counter(); all_edges=set(); nframes=0
            for f in journal:
                if f['aliases']: nframes+=1
                for k,v in f['aliases'].items():
                    if k!=v: all_edges.add((f['robot'],k,v))
                summary.update({k:v for k,v in f['diagnostics'].items() if isinstance(v,(int,float))})
            report['arms'][arm]['mechanism']=dict(distinct_child_parent_bindings=len(all_edges),frames_with_aliases=nframes,
                diagnostic_sums=dict(summary))
    with dst.open('x') as fd: json.dump(report,fd,indent=2,sort_keys=True,allow_nan=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('action',choices=['predict','grade'])
    p.add_argument('clip',type=Path);p.add_argument('control',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--native',type=Path);p.add_argument('--reference',type=Path);p.add_argument('--report',type=Path)
    p.add_argument('--arms',choices=['history','parent','weighted','depth','depth_weighted'],nargs='*',
                   default=['parent','weighted'])
    a=p.parse_args()
    if a.action=='predict':
        if a.native is None or not a.arms:p.error('Prediction requires a native perception recording and >=1 arm')
        predict(a.clip,a.native,a.control,a.out,a.arms,a.reference)
    elif a.report is None:p.error('Grading requires a new report file')
    else:grade(a.clip,a.control,a.out,a.arms,a.report)
