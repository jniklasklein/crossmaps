"""Chronological, independent dense-part IDs. No terminal/shared map in prediction.

Only current measured masks and source-local poses form tracks. Cross-rover
geometry is recomputed on RGB-D captures as they arrive, independent of part
matches. A pending link never renders a confirmed ID; even confirmed links
name only the particular measured parts, not adjacent source-local entities.
"""
import argparse
from collections import Counter,defaultdict,deque
from dataclasses import replace
from itertools import combinations
import json
from pathlib import Path
import time
import cv2
import numpy as np

from replay_part_links import load_inputs
from replay_dense_observations import predict,STRIDE
from replay_dense_links import observations,similarity
from collab_geometry import verify_rgbd


def sparse_measured(f):
    z=f['depth'][::STRIDE,::STRIDE]
    masks=predict(f['rgb'],f['depth'])[0] & (np.isfinite(z)&(z>.18)&(z<7.))[None]
    # All metric coordinates here are in the *local* source session.
    raw=observations(f,f['T_local_camera'],masks)
    rank=lambda p: .40*p.salience+.40*min(1.,p.boundary/.50)+.15*(1-p.plane)+.05*min(1,len(p.xyz)/30)
    used=np.zeros(z.size,bool); rows=[]
    for o in sorted(raw,key=lambda p:(-rank(p),int(p.sid))):
        if not .05<=o.scale<=.85 or len(o.xyz)<8 or o.boundary<.13 or o.salience<.40:continue
        # Never give overlapping observed pixels two part IDs, nor relabel a
        # clipped remainder using the original region's appearance/depth stats.
        if used[o.mask].any():continue
        used[o.mask]=True;rows.append(o)
        if len(rows)==24:break
    return rows


def unique_pairs(matrix,minimum,margin):
    found=[]
    for i,j in zip(*np.where(matrix>=minimum)):
        rivals=[0.,*np.delete(matrix[i],j),*np.delete(matrix[:,j],i)]
        if matrix[i,j]-max(rivals)>=margin:found.append((int(i),int(j)))
    return found


class Local:
    def __init__(self):self.tracks={};self.next=0
    def step(self,f,rows):
        now=f['stamp_ns']
        self.tracks={k:t for k,t in self.tracks.items() if now-t[0]<=90e9}
        old=list(self.tracks);mat=np.zeros((len(rows),len(old)))
        for i,p in enumerate(rows):
            for j,k in enumerate(old):
                _,a,b=self.tracks[k]
                if np.linalg.norm(a.center-p.center)>.05+.40*max(a.scale,p.scale):continue
                mat[i,j]=min(similarity(p,a,False),similarity(p,b,False))
        paired=dict(unique_pairs(mat,.69,.045));published={}
        for i,p in enumerate(rows):
            if i in paired:
                k=old[paired[i]];_,a,_=self.tracks[k];self.tracks[k]=(now,a,p)
            elif (mat.shape[1] and mat[i].max()>=.55) or len(self.tracks)>=128:continue
            else:
                self.next+=1;k=f['source_id']+':dense:'+str(self.next);self.tracks[k]=(now,p,p)
            published[k]=p
        return published


def transformed(o,T):
    p=np.ascontiguousarray(o.xyz@T[:3,:3].T+T[:3,3],np.float32)
    lo,hi=np.quantile(p,[.04,.96],axis=0)
    return replace(o,xyz=p,center=o.center@T[:3,:3].T+T[:3,3],low=lo,high=hi)


def cross_score(a,b):
    score=similarity(a,b,True)
    if score<.78:return 0.
    rad=np.clip(.026+.04*min(a.scale,b.scale),.03,.055)
    dist=lambda x,y:cv2.batchDistance(x,y,cv2.CV_32F,normType=cv2.NORM_L2SQR,K=1)[0][:,0]
    ca,cb=[float((dist(x,y)<rad**2).mean()) for x,y in ((a.xyz,b.xyz),(b.xyz,a.xyz))]
    if min(ca,cb)<.58 or max(ca,cb)<.80:return 0.
    return .62*score+.22*min(ca,cb)+.16*max(ca,cb)


def moved(a,b):
    pose,other=a['T_local_camera'],b['T_local_camera']
    return (a['id']!=b['id'] and (np.linalg.norm(pose[:3,3]-other[:3,3])>=.12 or
            pose[:3,2]@other[:3,2]<np.cos(np.deg2rad(8))) and
            np.mean(np.abs(a['_view_thumbnail']-b['_view_thumbnail']))>=.12)


def agrees(p,q):
    # Order the two factors by source, not by which capture arrived last.
    a,b,T=p; c,d,U=q
    if a['id']==c['id'] or b['id']==d['id'] or not (moved(a,c) or moved(b,d)):return False
    error=np.linalg.inv(T)@U
    # Evaluate disagreement at these observations' camera origins rather than
    # at a distant arbitrary local-world origin.
    for f in (a,c):
        t=f['T_local_camera'][:3,3]
        if np.linalg.norm(error[:3,:3]@t+error[:3,3]-t)>.10:return False
    return np.trace(error[:3,:3])>=1+2*np.cos(np.deg2rad(5.))


def capture_ref(f):
    """Pending witnesses do not keep historical RGB, depth or masks alive."""
    return {k:f[k] for k in ('id','T_local_camera','_view_thumbnail')}


def peer_candidates(f, peers):
    if not peers:return []
    newest=peers[-1]; ranks=[]
    for item in peers:
        g=item[0]
        if g['id']==newest[0]['id'] or g.get('feature_space_id')!=f.get('feature_space_id'):continue
        a,b=f.get('global_descriptor'),g.get('global_descriptor')
        if a is None or b is None or a.shape!=b.shape or a.ndim!=1:continue
        value=float(a@b)
        if np.isfinite(value):ranks.append((value,item))
    return [newest]+([max(ranks,key=lambda v:v[0])[1]] if ranks else [])


def stream(frames, *, on_decision=None, on_measured=None, collect_evidence=True):
    """Accept an arrival-order iterator, optionally emitting reversible part evidence.

    on_measured(frame, {source_local_part_id: Observation}) sees only the
    current stride-4 measured pixels. on_decision receives part-only deltas
    after conflict checks; both callbacks run before the next frame is read.
    Disable collect_evidence when the unbounded evaluation log is not wanted.
    Scope is a two-rover fixed-session trial (never inherit IDs on reset).
    """
    trackers=defaultdict(Local);recent=defaultdict(lambda:deque(maxlen=18));log=defaultdict(list)
    pending={};eligible={};counts=Counter();first={};elapsed=0.;revoked=set();active=set();sessions={}
    # Evaluation log stores sparse capture masks only; it is never queried
    # by track assignment, frame retrieval, RGB-D checks or decision code.
    for n,f in enumerate(frames):
        tic=time.monotonic();r=f['robot_id']
        if sessions.setdefault(r,f['source_id'])!=f['source_id'] or len(sessions)>2:
            raise ValueError('New trial needed when either rover changes source session')
        rows=trackers[f['source_id']].step(f,sparse_measured(f))
        if on_measured is not None:on_measured(f,rows)
        if collect_evidence:
            for k,p in rows.items():log[k].append((f['id'],p.mask))
        peers=[item for robot,hist in recent.items() if robot!=r for item in hist if item[1] and rows]
        if peers:
            # Two deterministic proposals: latest peer and best global DINO
            # from earlier captures. No stored loop IDs, route labels or GT.
            for g,other in peer_candidates(f,peers):
                counts['camera_pairs_checked']+=1;v=verify_rgbd(f,g)
                if not v.get('ok'):continue
                counts['camera_pairs_verified']+=1
                T=g['T_local_camera']@v['T_target_source']@np.linalg.inv(f['T_local_camera'])
                left=list(rows);right=list(other);mat=np.zeros((len(left),len(right)))
                for i,k in enumerate(left):
                    p=transformed(rows[k],T)
                    for j,l in enumerate(right):
                        q=other[l]
                        if np.linalg.norm(p.center-q.center)<=.10+.42*max(p.scale,q.scale):mat[i,j]=cross_score(p,q)
                for i,j in unique_pairs(mat,.83,.055):
                    a,b=left[i],right[j];w=(capture_ref(f),capture_ref(g),T) if a<b else (capture_ref(g),capture_ref(f),np.linalg.inv(T))
                    key=tuple(sorted((a,b)));counts['positive_exposure_pairs']+=1
                    if key not in pending and len(pending)>=512:
                        old=next((t for t in pending if t not in eligible),None)
                        if old is None:continue
                        del pending[old]
                    history=pending.setdefault(key,deque(maxlen=8))
                    if any(agrees(p,w) for p in history):
                        if key not in eligible and len(eligible)<128:
                            eligible[key]=n;first[key]=[list((p[0]['id'],p[1]['id'])) for p in history if agrees(p,w)][:1]+[[w[0]['id'],w[1]['id']]]
                    history.append(w)
        # No selecting today's link based on tomorrow's evidence. If a
        # different corroborated peer later claims an endpoint, revoke both.
        by_member=defaultdict(list)
        for pair in eligible:
            for k in pair:by_member[k].append(pair)
        for pairs in by_member.values():
            if len(pairs)>1:revoked.update(pairs)
        current=set(eligible)-revoked
        if on_decision is not None:
            for state,changes in [('retracted',active-current),('witnessed',current-active)]:
                for pair in sorted(changes):
                    on_decision(dict(state=state,parts=pair,at_frame=f['id'],at_capture=n+1,
                                     witnesses=tuple(tuple(ids) for ids in first[pair])))
        active=current;recent[r].append((f,rows));counts['captures']+=1;elapsed+=time.monotonic()-tic
    accepted={k:v for k,v in eligible.items() if k not in revoked}
    return accepted,log,dict(counts,local_ids=sum(t.next for t in trackers.values()),corroborated=len(eligible),revoked=len(revoked),
                              accepted=len(accepted),mean_ms=round(1000*elapsed/max(1,counts['captures']))),first


def run(path,baseline=None):
    _,recorded,_=load_inputs(path)
    # Strip all shared-map state, scored annotations, constraints and local
    # entity IDs at the prediction boundary. Preserve original arrival order.
    keys=('id','robot_id','session_id','source_id','seq','stamp_ns','rgb','depth','K','T_local_camera',
          'global_descriptor','feature_space_id','_view_thumbnail','points_camera','colors')
    frames=[{k:f[k] for k in keys if k in f} for f in recorded]
    accepted,log,stats,witnesses=stream(frames)
    return grade(path,frames,accepted,log,stats,witnesses,json.loads(baseline.read_bytes()) if baseline else None)


def grade_inputs(ground):
    from score_dense_links import annotate
    from score_entities import BACKGROUND,classify
    gt,instances,visible=ground
    hist={fid:np.bincount(lb[lb>=0],minlength=max(instances)+1) for fid,(_,lb) in gt.items()}
    def judge(a,b,log,keep):
        subjects=[];spill=False;switch=False;source_pixels=[]
        for k in (a,b):
            labels=[];points=0;votes=Counter()
            for fid,flat in log[k]:
                if keep is not None and fid not in keep:continue
                r,lb=gt[fid];mask=np.zeros(lb.shape,bool);mask.ravel()[flat]=1
                an=annotate(lb,mask,instances,hist[fid],r)
                measured=lb.ravel()[flat];points+=len(measured)
                values,counts=np.unique(measured[measured>=0],return_counts=True)
                votes.update({instances[int(i)] if i else BACKGROUND:int(n) for i,n in zip(values,counts)})
                labels.append(an['truth']);spill|=an['neighbor_spill']
            c=Counter(l for l in labels if l is not None);switch|=len(c)>1
            label,n=c.most_common(1)[0] if c else (None,0)
            subjects.append(label if n>=.70*len(labels) else None)
            target,pixel_kind=classify(votes,points)
            source_pixels.append(dict(captures=len(labels),total=points,known=sum(votes.values()),physical_majority=target,
                majority_kind=pixel_kind,ranked_samples=votes.most_common(3)))
        if None in subjects:outcome='unscored'
        elif subjects[0]!=subjects[1]:outcome='wrong'
        elif subjects[0] not in visible or subjects[0].startswith('architecture/'):outcome='structure_or_not_joint'
        else:outcome='correct_furnishing'
        return dict(parts=[a,b],targets=subjects,outcome=outcome,neighbor_spill=bool(spill),
                    conflicting_track=bool(switch),measured_source_pixel_votes=source_pixels)
    return judge


def grade(path,frames,accepted,log,stats,witnesses,baseline,judge=None):
    """All simulator truth and native outcome names enter only *after* stream."""
    if judge is None:
        from score_dense_links import label_run
        judge=grade_inputs(label_run(path,physical_surfaces=True))
    outcomes=Counter();by_obj=defaultdict(list);links=[];clean=set();one=set()
    for (a,b),t in accepted.items():
        row=judge(a,b,log,None);outcome=row['outcome'];target=row['targets'][0]
        outcomes[outcome]+=1
        if outcome=='correct_furnishing':
            by_obj[target].append([a,b]);one.add(target)
            if not (row['neighbor_spill'] or row['conflicting_track']):clean.add(target)
        links.append(dict(row,first_confirmed_capture_number=t+1,witnesses=witnesses[(a,b)]))
    if baseline:
        if baseline['run']!=path.name or baseline['captures']!=len(frames):raise ValueError('Baseline cohort mismatch')
        old=set(baseline['results']['control']['furnishings']['recovered_names'])
    else:old=set()
    return dict(run=path.name,captures=len(frames),statistics=stats,outcomes=outcomes,links=links,
        distinct_correct=sorted(one),clean_distinct_correct=sorted(clean),correct_but_already_in_reference=sorted(one&old),
        increments=sorted(one-old),clean_increments=sorted(clean-old),reference_distinct=len(old),
        duplicates_in_part_channel=sum(len(v)-1 for v in by_obj.values()),union_distinct=len(one|old))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--output',type=Path);args=p.parse_args()
    if args.output and (args.output.exists() or '.runtime' in args.output.resolve().parts):p.error('Choose a fresh report outside recordings')
    cv2.setNumThreads(1);result=json.dumps(run(args.run,args.baseline),allow_nan=False,indent=2)
    if args.output:
        with args.output.open('x') as dest:dest.write(result+'\n')
    else:print(result)
