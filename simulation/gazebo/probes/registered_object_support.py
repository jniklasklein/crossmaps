"""OpenMulti-inspired offline upper layer: reciprocal support on confirmed camera pairs.

Separate commands freeze the terminal camera transforms, predict candidate
object edges without labels, then grade with held-out Gazebo identity rasters.
No shared ID is assigned. A terminal camera graph is not an online result.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def aggregate(manifest, files):
    """Same capture ordering and binary digest contract as the sealed local A/B."""
    from preassign_shared import clip_order
    order=clip_order(manifest)
    if set(files)!={p for _,_,p in order}:raise ValueError('Incomplete source file population')
    h=hashlib.sha256()
    for _,_,p in order:h.update(bytes.fromhex(files[p]))
    return h.hexdigest()


def save(path, data):
    with path.open('x') as out:
        json.dump(data, out, indent=2, allow_nan=False)
        out.write('\n')


def freeze(clip, inputs, config, out):
    from preassign_shared import clip_order, predict
    from collab_config import load_config
    m=json.loads((clip/'manifest.json').read_bytes())
    cfg=load_config(config)['backend'].copy()
    if cfg['shadow_mode']:raise ValueError('Need automatic base profile')
    cfg.update(encounter_local_constraints=True,encounter_strict_retry=True,material_contradiction_veto=True)
    graph,_,headers,_,_=predict(clip,{'robots':m['robots']},inputs,cfg)
    index={x['id']:x for x in headers}
    pairs=[]
    for k,e in sorted(graph.constraints.items()):
        if e['kind']!='loop' or not e['active']:continue
        s,t=(index[e[key]] for key in ('source_frame','target_frame'))
        if s['robot']==t['robot']:continue
        pairs.append(dict(id=k,source=s['rel'],target=t['rel'],T=np.asarray(e['T_targetcamera_sourcecamera']).tolist()))
    sha=hashlib.sha256()
    for _,_,p in clip_order(m):sha.update(bytes.fromhex(digest(inputs/p)))
    save(out,dict(manifest_sha256=digest(clip/'manifest.json'),native_packet_sha256=sha.hexdigest(),
                  config_sha256=digest(config), terminal_direct_pairs=pairs))


def load(clip, root, rel):
    with np.load(clip/rel,allow_pickle=False) as s,np.load(root/'rasters'/rel,allow_pickle=False) as r:
        if int(r['stamp_ns'])!=int(Path(rel).stem):raise ValueError('Stamp mismatch')
        owners=r['owners']; pal=r['local_ids']; depth=s['depth']; K=s['K']
        sy=(depth.shape[0]+owners.shape[0]-1)//owners.shape[0]
        sx=(depth.shape[1]+owners.shape[1]-1)//owners.shape[1]
        if sx!=sy or depth[::sy,::sx].shape!=owners.shape:raise ValueError('Unregistered raster shape')
        return (owners,[str(i) for i in pal],depth[::sy,::sx],K,sx,s['T_local_camera'])


def local_name(index,pal):
    return pal[index-1] if pal else str(index)


def directed(source,target,T):
    """Vote only at fresh, depth-consistent peer samples, including unowned in denominator."""
    own,_,z,K,step,_=source
    target_own,_,depth,L,stride,_=target
    y,x=np.nonzero((own>0)&np.isfinite(z)&(z>.18)&(z<7.))
    d=z[y,x]; ids=own[y,x]
    points=np.column_stack(((step*x-K[0,2])*d/K[0,0],(step*y-K[1,2])*d/K[1,1],d))
    q=points@T[:3,:3].T+T[:3,3]
    front=q[:,2]>.18; q=q[front]; idx=ids[front]; dz=q[:,2]
    u=np.rint((L[0,0]*q[:,0]/dz+L[0,2])/stride).astype(int)
    v=np.rint((L[1,1]*q[:,1]/dz+L[1,2])/stride).astype(int)
    inside=(u>=0)&(u<depth.shape[1])&(v>=0)&(v<depth.shape[0])
    u,v,dz,idx=(a[inside] for a in (u,v,dz,idx))
    visible=np.isfinite(depth[v,u])&(np.abs(depth[v,u]-dz)<=.025+.01*dz)
    peer=target_own[v[visible],u[visible]]
    out={}
    for k,n in zip(*np.unique(ids,return_counts=True)):
        votes=peer[idx[visible]==k]
        keys,hits=np.unique(votes[votes>0],return_counts=True)
        if not len(keys):continue
        order=np.argsort(-hits,kind='stable')
        best=int(hits[order[0]])
        next_best=int(hits[order[1]]) if len(order)>1 else 0
        # A tiny exposed corner, a chance fluke at a depth edge or two competing
        # labels in a single envelope are not evidence of whole-object equivalence.
        if best>=12 and best>=.35*n and best>=.6*len(votes) and best-next_best>=.15*len(votes):
            out[int(k)]=int(keys[order[0]])
    return out


def different(A,B):
    return (np.linalg.norm(A[:3,3]-B[:3,3])>=.06 or
            np.trace(A[:3,:3].T@B[:3,:3]) < 1+2*math.cos(math.radians(5)))


def corroborates(a,b):
    return (a[0]!=b[0] and a[1]!=b[1] and (different(a[2],b[2]) or different(a[3],b[3])))


def unseen_witnesses(rows):
    """Retrospective three-positive consistency, not a held-out test of all views.

    Also force *all three* pairs to differ in actual viewpoint on at least
    one rover. Repeated stationary frames don't establish this check.
    """
    return [[z[0],z[1]] for z in rows if any(corroborates(x,y) and corroborates(z,x) and corroborates(z,y)
                     for i,x in enumerate(rows) for y in rows[i+1:])]


def propose(clip, root, transforms, out):
    src=json.loads(transforms.read_bytes())
    if digest(clip/'manifest.json')!=src['manifest_sha256']:raise ValueError('Different clip')
    events=defaultdict(list); cache={}; at={}
    for e in src['terminal_direct_pairs']:
        p,q=e['source'],e['target']; T=np.asarray(e['T'])
        for path in (p,q):
            if path not in cache:cache[path]=load(clip,root,path)
        a,b=cache[p],cache[q]
        f=directed(a,b,T);r=directed(b,a,np.linalg.inv(T))
        for i,j in f.items():
            if r.get(j)!=i:continue
            left,right=(p,local_name(i,a[1]),a[-1]),(q,local_name(j,b[1]),b[-1])
            if Path(left[0]).parent.name>Path(right[0]).parent.name:left,right=right,left
            k=(left[1],right[1]); events[k].append((left[0],right[0],left[2],right[2]))
    confirmed={k for k,rows in events.items() if any(corroborates(x,y) for i,x in enumerate(rows) for y in rows[i+1:])}
    # Do not let a local ID form a many-to-one bridge (or vice versa).
    ca,cb=(Counter(k[i] for k in confirmed) for i in (0,1))
    for k,rows in sorted(events.items()):
        at[k]=dict(a=k[0],b=k[1],at=[[r[0],r[1]] for r in rows],distinct_view=k in confirmed,
                   third_view_checks=unseen_witnesses(rows),
                   unique_and_corroborated=k in confirmed and ca[k[0]]==cb[k[1]]==1)
    m=json.loads((clip/'manifest.json').read_bytes())
    pairs=[sorted([e['source'],e['target']]) for e in src['terminal_direct_pairs']]
    sensors={v['path']:digest(clip/v['path']) for rows in m['robots'].values() for v in rows}
    rasters={v['path']:digest(root/'rasters'/v['path']) for rows in m['robots'].values() for v in rows}
    save(out,dict(transforms_sha256=digest(transforms),manifest_sha256=src['manifest_sha256'],
                  source_rasters=rasters,rasters_sha256=aggregate(m,rasters),sensors_sha256=aggregate(m,sensors),
                  camera_pairs=len(src['terminal_direct_pairs']),registered_pairs=pairs,events=list(at.values())))


def target_funnel(pairs, visible, pure, events, endpoint):
    """Evaluation-only: where did each genuinely co-visible object stop?

    Count a repeated camera exposure once per rover in the capture columns,
    not once per graph constraint. Do not select frames by matcher success.
    """
    records={}
    for a,b in pairs:
        for obj in visible[a]&visible[b]:
            r=records.setdefault(obj,dict(pair_views=0,both_owners=0,reciprocal=set(),
                exposures=[set(),set()],owned=[set(),set()],positive=[set(),set()]))
            r['pair_views']+=1
            for i,path in enumerate((a,b)):
                r['exposures'][i].add(path)
                if obj in pure[path]:r['owned'][i].add(path)
            r['both_owners']+=int(obj in pure[a] and obj in pure[b])
    for e in events:
        for a,b in e['at']:
            obj=endpoint(a,e['a'])
            if obj in records and obj in visible[a]&visible[b] and obj==endpoint(b,e['b']):
                r=records[obj];r['reciprocal'].add((a,b))
                r['positive'][0].add(a);r['positive'][1].add(b)
    return {obj:dict(visible_pairs=r['pair_views'],both_pure_owner_pairs=r['both_owners'],
               reciprocal_pure_pairs=len(r['reciprocal']),distinct_visible_a_b=list(map(len,r['exposures'])),
               distinct_pure_owner_a_b=list(map(len,r['owned'])),distinct_reciprocal_a_b=list(map(len,r['positive'])))
            for obj,r in sorted(records.items())}


def grade(clip,root,prediction,out):
    p=json.loads(prediction.read_bytes());m=json.loads((clip/'manifest.json').read_bytes())
    if p['manifest_sha256']!=digest(clip/'manifest.json'):raise ValueError('Different source clip')
    if p['rasters_sha256']!=aggregate(m,p['source_rasters']):raise ValueError('Raster bank mismatch')
    names={int(k):v for k,v in m['evaluation']['instances'].items()}
    # Independent lifetime purity, including generic structure, across ALL
    # frames that own pixels, not just favorable matches inside registered pairs.
    hist=defaultdict(Counter); snapshots=defaultdict(Counter);visible={}
    for r,rows in m['robots'].items():
        for row in rows:
            path=row['path']; raster=root/'rasters'/path
            if digest(raster)!=p['source_rasters'][path]:raise ValueError('Prediction changed')
            with np.load(raster,allow_pickle=False) as d, np.load(clip/'evaluation'/path,allow_pickle=False) as g:
                ow,gt,pal=d['owners'],g['labels'],d['local_ids'].tolist()
                visible[path]={names[int(idx)] for idx,n in zip(*np.unique(gt,return_counts=True)) if idx>0 and n>=12}
                ok=(ow>0)&(gt>=0); scale=max(names)+1
                keys,counts=np.unique(ow[ok].astype(np.int64)*scale+gt[ok],return_counts=True)
                for key,n in zip(keys,counts):
                    slot,cls=divmod(int(key),scale)
                    label=local_name(slot,pal)
                    hist[r,label][cls]+=int(n); snapshots[path,label][cls]+=int(n)
    def endpoint(h):
        if not h:return None
        idx,n=h.most_common(1)[0]
        return names[idx] if idx and n>=12 and n>=.8*sum(h.values()) else None
    clean=defaultdict(set)
    for (path,label),counts in snapshots.items():
        obj=endpoint(counts)
        if obj:clean[path].add(obj)
    funnel=target_funnel(p['registered_pairs'],visible,clean,p['events'],lambda path,label:endpoint(snapshots[path,label]))
    arms={}
    for stage in ('all_reciprocal','distinct_view','unique_and_corroborated','third_distinct_view'):
        outcomes=Counter(); targets=set(); wrong=[]
        for e in p['events']:
            if stage=='third_distinct_view':
                if not (e['unique_and_corroborated'] and e['third_view_checks']):continue
            elif stage!='all_reciprocal' and not e[stage]:continue
            a,b=endpoint(hist['rover_a',e['a']]),endpoint(hist['rover_b',e['b']])
            if stage=='third_distinct_view':
                # Require the local lifetime identity AND ALL directly testable
                # withheld views to agree, not a best-of-one witness.
                checks=[(endpoint(snapshots[x,e['a']]),endpoint(snapshots[y,e['b']])) for x,y in e['third_view_checks']]
                if any(c and d and c!=d for c,d in checks):
                    outcomes['conflict']+=1;wrong.extend([c,d] for c,d in checks if c and d and c!=d);continue
                if not a or not b or any(c!=a or d!=b for c,d in checks):
                    outcomes['ambiguous_or_unowned']+=1;continue
            if a is None or b is None:outcomes['ambiguous_or_unowned']+=1
            elif a==b:outcomes['agree']+=1;targets.add(a)
            else:outcomes['conflict']+=1;wrong.append([a,b])
        arms[stage]=dict(counts=dict(outcomes),distinct_objects=sorted(targets),conflicts=wrong)
    save(out,dict(method='Diagnostic on terminal active direct camera constraints, not new shared IDs or an online estimate.',
                  prediction_sha256=digest(prediction),manifest_sha256=p['manifest_sha256'],camera_pairs=p['camera_pairs'],
                  rasters_sha256=p['rasters_sha256'],sensors_sha256=p['sensors_sha256'],
                  transforms_sha256=p['transforms_sha256'],results=arms,covisible_target_funnel=funnel))


def compare(transforms,reference,local_reference,native,recovery,out):
    a,b,tr,ref=(json.loads(p.read_bytes()) for p in (native,recovery,transforms,reference))
    local=json.loads(local_reference.read_bytes())['routes']['full_maze']['receipt']
    bank={k:v['ordered_content_sha256'] for k,v in local['input_output'].items()}
    if not (a['transforms_sha256']==b['transforms_sha256']==digest(transforms)
            and a['manifest_sha256']==b['manifest_sha256']==tr['manifest_sha256']==ref['manifest_sha256']==local['manifest_sha256']
            and a['sensors_sha256']==b['sensors_sha256']==bank['sensors']
            and a['rasters_sha256']==bank['rasters'] and b['rasters_sha256']==bank['output']
            and tr['native_packet_sha256']==ref['input_digest']==bank['shared_inputs']
            and tr['config_sha256']==ref['config_sha256']):
        raise ValueError('Mismatched geometry, sensor data or native evidence')
    if len(tr['terminal_direct_pairs'])!=ref['closure_geometry']['active']['total']:
        raise ValueError('Different active camera constraint population')
    for arm in (a,b):
        for stage in arm['results'].values():
            stage['not_in_native_published_roster']=sorted(set(stage['distinct_objects'])-set(ref['shared_objects']))
    save(out,dict(schema=2,probe_sha256=digest(Path(__file__)),capture_geometry=tr,
        local_reference_sha256=digest(local_reference),published_reference_sha256=digest(reference),
        native=a,recovered=b,
        published_baseline=ref['score'],notes=[
            'Local rasters only; source-local counterpart candidates computed after mapping, from estimated terminal camera constraints. This is not online shared recall.',
            'Strict lifetime endpoint truth includes generic structure in purity. Unjudgeable candidates are not counted as either correct or incorrect.',
            'Third-view stage asks whether a third reciprocal success exists at independent camera endpoints/viewpoints and whether the judged labels agree. Failed/occluded third views are not in its denominator. This is retrospective consistency, not predictive accuracy.']))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    for name,args in [('freeze','clip inputs config out'),('propose','clip root transforms out'),('grade','clip root prediction out'),
                      ('compare','transforms reference local_reference native recovery out')]:
        cmd=sub.add_parser(name)
        for arg in args.split():cmd.add_argument(arg,type=Path)
    ns=vars(parser.parse_args());mode=ns.pop('action');{'freeze':freeze,'propose':propose,'grade':grade,'compare':compare}[mode](**ns)
