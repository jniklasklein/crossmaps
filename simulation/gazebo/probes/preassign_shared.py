"""Replay *pre-assignment* treatment outputs through a cold production shared mapper.

The local experiment calls save_capture once per processed sensor frame in
each arm. No historical identities, map, oracle pose or surface labels are
used by the matcher; the independent Gazebo judge runs after prediction.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

APP=Path(__file__).resolve().parents[3]/'crossmaps_dino_experimental'
sys.path.insert(0,str(APP))
SURFACE_ARRAYS=('points_camera','dino','clip','capture_dino')
FRAME_ARRAYS=('T_local_camera','T_camera_base','K','points_camera','colors','global_descriptor')
META_KEYS=('robot_id','session_id','seq','stamp_ns','rgb_stamp_ns','calibration_id','feature_space_id',
           'integration_allowed','pose_quality','part_mask_pairs','capture_dino_version')


def _jsonable(o):
    if isinstance(o,np.ndarray):return o.tolist()
    if isinstance(o,np.generic):return o.item()
    raise TypeError(type(o).__name__)


def _sensor_digest(rgb,depth):
    h=hashlib.sha256()
    for arr in (rgb,depth):
        a=np.ascontiguousarray(arr)
        h.update(str((a.shape,a.dtype.str)).encode());h.update(a.data)
    return h.hexdigest()


def save_capture(directory, f):
    """Export GT-free, arm-native mapper outputs including fresh segment/owner decisions."""
    directory=Path(directory)
    robot=f['robot_id']
    if robot not in ('rover_a','rover_b') or '.runtime' in directory.resolve().parts:
        raise ValueError('This probe writes two simulated rovers to scratch only')
    dst=directory/robot/f"{int(f['stamp_ns'])}.npz"
    dst.parent.mkdir(parents=True,exist_ok=True)
    metadata={k:f[k] for k in META_KEYS if k in f}
    metadata['sensor_sha256']=_sensor_digest(f['rgb'],f['depth'])
    data={k:f[k] for k in FRAME_ARRAYS if f.get(k) is not None}
    rows=[]
    for i,s in enumerate(f.get('surfaces',())):
        rows.append({k:s[k] for k in ('local_id','entity_id','quality','observation_support') if k in s})
        for k in SURFACE_ARRAYS:
            if s.get(k) is not None:data[f's{i}_{k}']=s[k]
    metadata['surfaces']=rows
    data['metadata']=np.asarray(json.dumps(metadata,default=_jsonable,allow_nan=False))
    with dst.open('xb') as stream:np.savez_compressed(stream,**data)


def swap_mask_channel(native,reference):
    """Offline intervention on one measurement channel; not an implementable input policy."""
    for k in ('robot_id','session_id','seq','stamp_ns','feature_space_id','calibration_id','integration_allowed'):
        if native.get(k)!=reference.get(k):raise ValueError('Different captures or feature space')
    if not np.allclose(native['T_local_camera'],reference['T_local_camera']):
        raise ValueError('Different source poses')
    mask=lambda s:str(s.get('entity_id','')).startswith('mask:')
    rows=[s for s in native['surfaces'] if not mask(s)]+[s for s in reference['surfaces'] if mask(s)]
    # Fresh pair metadata is built before adding supplemental trackers. Do not
    # allow pair votes on any replaced measurement even if a future version changes that.
    affected={str(s['local_id']) for f in (native,reference) for s in f['surfaces'] if mask(s)}
    for f in (native,reference):
        if any(affected.intersection(map(str,p['local_ids'])) for p in f.get('part_mask_pairs',())):
            raise ValueError('Supplemental pair votes cannot survive a channel swap')
    if len({str(s['local_id']) for s in rows})!=len(rows): raise ValueError('Channel swap would duplicate a source ID')
    return dict(native,surfaces=rows)


def load_capture(directory,robot,stamp,sensor,mask_reference=None):
    with np.load(Path(directory)/robot/f'{stamp}.npz',allow_pickle=False) as d:
        f=json.loads(d['metadata'].item())
        if f['robot_id']!=robot or f['stamp_ns']!=stamp or f.pop('sensor_sha256')!=_sensor_digest(sensor['bgr'],sensor['depth']):
            raise ValueError('Observation not from this sensor capture')
        f.update({k:d[k] for k in FRAME_ARRAYS if k in d})
        for i,s in enumerate(f['surfaces']):
            s.update({k:d[f's{i}_{k}'] for k in SURFACE_ARRAYS if f's{i}_{k}' in d})
    if not np.allclose(f['K'],sensor['K']):
        raise ValueError('Capture calibration changed')
    f=dict(f,rgb=sensor['bgr'],depth=sensor['depth'],received_monotonic=stamp*1e-9)
    if mask_reference is not None:
        f=swap_mask_channel(f,load_capture(mask_reference,robot,stamp,sensor))
    return f


def clip_order(manifest):
    rows=[(int(row['stamp_ns']),r,row['path']) for r,entries in manifest['robots'].items() for row in entries]
    if set(manifest['robots'])!={'rover_a','rover_b'} or len(rows)!=len({(r,t) for t,r,_ in rows}):
        raise ValueError('Need unique capture IDs from both rovers')
    return sorted(rows)


def predict(clip, manifest, directory, config, extra_every=0, mask_reference=None, await_capture=None, observe_ingest=None):
    from collab_backend import Backend, identifier
    from collab_shared_ids import effective_shared_roster
    if extra_every not in (0,4):raise ValueError('Only the stated native/4th-input policy is supported')
    class CadenceSensitivity(Backend):
        def _retention_decision(self,source,obs,last):
            keep,why=super()._retention_decision(source,obs,last)
            if not keep and obs['seq']%4==0:return True,'offline_every_fourth_capture'
            return keep,why
    b=(CadenceSensitivity if extra_every else Backend)(config=config)
    if b.config['shadow_mode']:raise ValueError('Need automatic, non-shadow decision mode')
    old={}; ledger=[]; headers=[]; latency=[]; cpu=[]
    import time
    for stamp,r,rel in clip_order(manifest):
        if await_capture is not None:
            await_capture(r,stamp,rel)  # producer synchronization, never timed as inference
        with np.load(clip/rel,allow_pickle=False) as sensor:
            f=load_capture(directory,r,stamp,sensor,mask_reference)
        fid=identifier('keyframe',r,f['session_id'],f['seq'])
        tic=time.perf_counter();cpu_start=time.process_time()
        b.ingest(f)
        cpu.append(time.process_time()-cpu_start)
        latency.append(1e3*(time.perf_counter()-tic))
        sessions={robot:b.sessions[s]['session_id'] for robot,s in b.robots.items()}
        groups=effective_shared_roster(b.scene_inputs(),sessions)
        cur={u['id']:g['id'] for g in groups for u in g['members']}
        ledger.append((fid,[(k,cur.get(k)) for k in sorted(old.keys()|cur.keys()) if old.get(k)!=cur.get(k)]))
        headers.append(dict(id=fid,robot=r,stamp=stamp,session=f['session_id'],rel=rel,kept=fid in b.keyframes,
                            seq=f['seq'],surface_count=len(f['surfaces']),feature_space=f.get('feature_space_id')))
        old=cur
        if observe_ingest is not None:
            observe_ingest(b, headers[-1])
    return b,ledger,headers,latency,cpu


def capture_votes(frame,labels,names,stride):
    from collab_scene_graph import _support
    from score_entities import POLICY, surface_votes, uid
    from score_scene_graph import node_names
    ids,counts=np.unique(labels[labels>0],return_counts=True)
    visible={names[int(i)] for i,c in zip(ids,counts) if c>=POLICY['min_visible_fraction']*labels.size}
    votes={}
    for s in frame.get('surfaces',()):
        if _support(s) is None:continue
        member=uid('entity',frame['robot_id'],frame['session_id'],str(s['entity_id']))
        v,n=votes.setdefault(member,[Counter(),0])
        points=s['points_camera']; v.update(surface_votes(points,frame['depth'],frame['K'],labels,names,stride))
        votes[member][1]=n+len(points)
    return visible,node_names(votes)


def classify_roster(order,owners,changes,by_capture):
    """Direct capture votes; mixed/unknown stay in denominator for trusted names.

    A wrong group or pot join can only be assessed where both robots have
    repeatedly named measured endpoints. An unevaluable group is not 'correct'.
    """
    from score_owner_conversion import trusted
    counts=defaultdict(Counter); source={}; links={}
    for fid,delta in zip(order,changes):
        if fid!=delta[0]:raise ValueError('Ledger clock mismatch')
        for owner,name in owners[fid].items():
            counts[owner][name]+=1
            source[owner]=by_capture[fid]
        for u,g in delta[1]:
            if g is None:links.pop(u)
            else:links[u]=g
    truth={u:trusted(c) for u,c in counts.items()}
    by_gid=defaultdict(lambda:defaultdict(set))
    for u,g in links.items():
        by_gid[g][source.get(u,'unscored')].add(truth.get(u))
    judged={}
    for gid,group in by_gid.items():
        names={n for objs in group.values() for n in objs if n is not None}
        both=all(any(n is not None for n in group[r]) for r in ('rover_a','rover_b'))
        state=('conflicting' if len(names)>1 else 'both_agree' if both else 'insufficient_labels')
        judged[gid]=dict(state=state,trusted_names=sorted(names),
                         pot_mix=len([n for n in names if n.startswith('tile_atrium/terracotta_')])>1)
    pot_support=defaultdict(lambda:defaultdict(set))
    for fid in order:
        for owner,name in owners[fid].items():
            if owner in links and name and name.startswith('tile_atrium/terracotta_'):
                pot_support[links[owner]][name].add(fid)
    mixed_pots={}
    for gid,by_pot in pot_support.items():
        repeated={n:len(fids) for n,fids in by_pot.items() if len(fids)>=2}
        if len(repeated)>1:mixed_pots[gid]=repeated
    return dict(counts=dict(Counter(v['state'] for v in judged.values())),groups=judged,
                any_named_pot_capture_groups=len(pot_support),
                groups_witnessed_on_multiple_pots_at_least_twice=mixed_pots)


def published_owner_types(backend,visible_votes,strict):
    """Distinguish local evidence families from dense native camera E labels."""
    from score_entities import uid
    from score_owner_conversion import trusted
    from collab_shared_ids import effective_shared_roster
    observations=defaultdict(Counter)
    for row in visible_votes.values():
        for u,n in row.items():observations[u][n]+=1
    sessions={r:backend.sessions[k]['session_id'] for r,k in backend.robots.items()}
    gids={g['id']:g['members'] for g in effective_shared_roster(backend.scene_inputs(),sessions)}
    out={}
    for n,obj in strict['objects'].items():
        if obj['final_state']!='shared':continue
        out[n]=defaultdict(list)
        for gid in obj['final_shared_ids']:
            for m in gids[gid]:
                u=m['id']; votes=observations[u]
                if not votes or trusted(votes)!=n:continue
                assert u==uid('entity',m['robot_id'],m['session_id'],m['local_id'])
                out[n][m['robot_id']].append(dict(local_id=m['local_id'],named_captures=votes[n],captures=sum(votes.values())))
    return out


def grade(clip,manifest,directory,b,ledger,headers,latency,cpu,mask_reference=None):
    from score_owner_conversion import conversion
    from collab_evaluation import error,rmse
    names={int(k):v for k,v in manifest['evaluation']['instances'].items()}
    stride=manifest['evaluation']['stride']
    from score_entities import POLICY
    vis=defaultdict(dict); prominent=defaultdict(dict); votes={}; by_capture={}; order=[]; poses=defaultdict(list)
    for h in headers:
        r,fid=h['robot'],h['id'];order.append(fid);by_capture[fid]=r
        with np.load(clip/'evaluation'/h['rel'],allow_pickle=False) as d:
            labels=d['labels']
            ids,counts=np.unique(labels[labels>0],return_counts=True)
            prominent[r][fid]={names[int(i)] for i,c in zip(ids,counts) if c>=POLICY['prominent_fraction']*labels.size}
            if fid in b.keyframes:
                retained=b.keyframes[fid]; sm=b.submaps[retained['submap_id']]
                if sm['aligned']:
                    poses[r].append((h['stamp'],sm['T_world_submap']@retained['T_submap_camera'],d['T_world_camera']))
        with np.load(clip/h['rel'],allow_pickle=False) as sensor:
            f=load_capture(directory,r,h['stamp'],sensor,mask_reference)
        # Registered evidence is authoritative for retained observations. On a
        # nonretained frame the accepted mapper surface can still be graded for
        # the observational ceiling, not retroactively made a registry witness.
        vis[r][fid],votes[fid]=capture_votes(b.keyframes.get(fid,f),labels,names,stride)
        if not f.get('integration_allowed', True):
            votes[fid]={}
    all_shared=conversion(order,by_capture,vis,votes,ledger)
    retained_votes={fid:votes[fid] if fid in b.keyframes else {} for fid in order}
    persisted=conversion(order,by_capture,vis,retained_votes,ledger)
    closure=[e for e in b.constraints.values() if e['kind']=='loop']
    relative=[]
    for ta,ea,ga in poses['rover_a']:
        if poses['rover_b']:
            _,eb,gb=min(poses['rover_b'],key=lambda x:abs(x[0]-ta))
            relative.append(error(np.linalg.inv(ea)@eb,np.linalg.inv(ga)@gb))
    def summary(c):
        return dict(jointly_visible=c['jointly_visible'],states=c['final_states'],
                    ever_correct_shared=c['ever_shared'],losses=c['losses_while_both_local'],
                    objects={n:{k:v for k,v in row.items() if k in ('first_both_local','first_shared','final_state','final_owners','final_shared_ids')}
                             for n,row in c['objects'].items()})
    # Judge the actual post-capture publication; importing here keeps scoring
    # and room labels out of both the local predictor and the shared backend.
    from whole_route_scorecard import grade as grade_whole_route, scoring_route_manifest
    roster=classify_roster(order,retained_votes,ledger,by_capture)
    stamps={r:[h['stamp'] for h in headers if h['robot']==r] for r in vis}
    route_score=grade_whole_route(order,by_capture,vis,votes,retained_votes,ledger,persisted,roster,
                                 scoring_route_manifest(clip,manifest),stamps,
                                 prominent=prominent,modeled=len(names))
    return dict(captures=len(headers),retained=len(b.keyframes),submaps=len(b.submaps),
                encoded_evidence_bytes_estimate=b.store_bytes,
                retained_by_robot=dict(Counter(h['robot'] for h in headers if h['kept'])),
                retained_capture_ids=sorted(b.keyframes),confirmed_cross_constraints=sum(e['active'] for e in closure),
                cross_constraint_states=dict(Counter(e['state'] for e in closure)),
                actual_identity_link_states=dict(Counter(e['state'] for e in b.entity_links.values())),
                estimated_cross_geometry=dict(nearest_B_for_each_retained_A=len(relative),
                    translation_rmse_m=rmse([x[0] for x in relative]),rotation_rmse_deg=rmse([x[1] for x in relative])),
                strict_on_retained=summary(persisted),strict_on_all_sensor_observations=summary(all_shared),
                correct_published_members=published_owner_types(b,retained_votes,persisted),
                final_roster_grade=roster,whole_route=route_score,
                backend_ingest_ms=dict(median=float(np.median(latency)),p95=float(np.percentile(latency,95)),
                                       total_s=sum(latency)/1000),
                backend_ingest_cpu_seconds=sum(cpu),
                surface_count=sum(h['surface_count'] for h in headers),feature_spaces=sorted({h['feature_space'] for h in headers}))


def run(clip,directory,config,extra_every=0,mask_reference=None,await_capture=None):
    from collab_config import load_config
    m=json.loads((clip/'manifest.json').read_bytes())
    settings=load_config(config)
    if {r['id']:r['domain'] for r in settings['robots']}!={'rover_a':80,'rover_b':81}:raise ValueError('Not maze config')
    # No GT masks and no GT poses in predict(). It only consumes the robot
    # sensor manifest and reads the estimator's outputs. Grade after the two
    # streams have finished. The same sorted clock resolves equal timestamps.
    b,steps,heads,ms,cpu=predict(clip,{'robots':m['robots']},directory,settings['backend'],extra_every,mask_reference,await_capture)
    result=grade(clip,m,directory,b,steps,heads,ms,cpu,mask_reference)
    return dict(schema=1,mask_channel='native' if mask_reference is None else 'counterfactual: replace all mask:/mask:part: rows with same-capture control rows (never union); preserve primary and structural channels; no new capture or GT input',
                retention_policy='unmodified' if not extra_every else 'native admission plus every fourth pose-admissible input sequence; extra measurements may change induced future admission',
                scope='Cold production ingest and automatic alignment. No shared graph or odometry alignment carried in. Visibility denominator: named GT instance area >=0.075% on at least one view per rover. Per-capture direct owner needs >=6 labeled samples, >=50% known, >=70% majority. Trusted names require >=2 supporting captures and >=80% purity including unknown; publication requires one clean canonical ID on both rovers. All sensor views use only local measurements; only retained views can vote in the production registry.',
                clip_manifest_sha256=hashlib.sha256((clip/'manifest.json').read_bytes()).hexdigest(),
                config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),**result)


def compare_outputs(control,warp):
    """Compare by physical object, never by raw canonical ID, across isolated arms."""
    for k in ('captures','clip_manifest_sha256','config_sha256','feature_spaces'):
        if control[k]!=warp[k]:raise ValueError(f'Unpaired arm inputs: {k}')
    report={}
    for key in ('strict_on_retained','strict_on_all_sensor_observations'):
        a,b=[x[key]['objects'] for x in (control,warp)]
        if a.keys()!=b.keys():raise ValueError('Different GT visibility cohort')
        states=lambda d:{k:v['final_state'] for k,v in d.items()}
        x,y=states(a),states(b)
        report[key]=dict(jointly_visible=len(x),control=control[key]['states'],warp=warp[key]['states'],
                         gained=[k for k in x if x[k]!='shared' and y[k]=='shared'],
                         lost=[k for k in x if x[k]=='shared' and y[k]!='shared'],
                         changed={k:[x[k],y[k]] for k in x if x[k]!=y[k]})
    return dict(same_retained_captures=control['retained_capture_ids']==warp['retained_capture_ids'],
                grade=report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('clip',type=Path);p.add_argument('shared_inputs',type=Path)
    p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--extra-every',type=int,choices=(0,4),default=0,help='Optional higher-cost retention sensitivity (not the native end-to-end comparison)')
    p.add_argument('--mask-reference',type=Path,help='Optional mechanistic diagnostic only: same-capture supplemental mask and compact rows from another arm')
    args=p.parse_args()
    if args.output.exists() or '.runtime' in args.output.resolve().parts:p.error('New output path outside recording storage required')
    result=run(args.clip,args.shared_inputs,args.config,args.extra_every,args.mask_reference)
    with args.output.open('x') as out:json.dump(result,out,indent=2,allow_nan=False);out.write('\n')
