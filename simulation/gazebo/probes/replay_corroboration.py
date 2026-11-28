"""Offline, causal replay of retained capture arrivals until confirmation or terminal.

No ROS/coordinator/recording writes. Never initialize from a historical loop,
scheduled pair, encounter window, simulator pose or operator decision. Only
the final run cutoff is used to exclude post-parking frames. This isolates
matching and corroboration; it does not model live scheduling/backpressure,
idle verifier time or frame admission. In --through-terminal mode the actual
keyframe graph solver and revision rules run after admission, but point clouds
and entity geometry are not rebuilt; neither is used in matching or revision.
"""
import argparse
from functools import lru_cache
import json
import math
from pathlib import Path
import re
import sys
import time
import zipfile

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'crossmaps_dino_experimental'))
from collab_backend import Backend
from collab_evaluation import error
from collab_geometry import valid_transform
from collab_retrieval import pair_key
try:
    from .score_separation import descriptors, load_json, member, plain_file
except ImportError:
    from score_separation import descriptors, load_json, member, plain_file


def read_inputs(evidence):
    score = load_json(evidence/'evaluation.json', 1024**2)
    bench = score['benchmark']
    if not score.get('terminal_sample') or bench['status']!='completed' or score['run_id']!=bench['run_id']:
        raise ValueError('Expected finished and frozen recording')
    cutoff = max(w['end_ns'] for w in bench['windows'])
    saved = load_json(evidence/'state.json', 32*1024**2)
    if set(saved['robots'])!={'rover_a','rover_b'} or set(saved['robots'].values())!=set(saved['sessions']):
        raise ValueError('Expected one session per rover')
    frames, seen = [], set()
    for robot, sid in saved['robots'].items():
        for key in saved['sessions'][sid]['keyframe_ids']:
            if not isinstance(key,str) or not re.fullmatch('[0-9a-f]{20}',key) or key in seen or len(seen)>=256:
                raise ValueError('Invalid retained frame inventory (cap 256)')
            seen.add(key)
            path = evidence/f'frame-{key}.npz'
            plain_file(path,32*1024**2)
            with zipfile.ZipFile(path) as z:
                meta = member(z,'metadata',metadata=True)
                for name,limit in [('rgb',16*1024**2),('depth',16*1024**2),('K',1024),('T_local_camera',1024)]:
                    if not 0<z.getinfo(name+'.npy').file_size<=limit:
                        raise ValueError('Oversized sensor array')
            if (meta['id'],meta['robot_id'],meta['source_id'])!=(key,robot,sid):
                raise ValueError('Identity mismatch')
            if meta['stamp_ns']>cutoff:
                continue
            if not math.isfinite(meta['received_monotonic']):
                raise ValueError('No monotonic capture receipt')
            with np.load(path,allow_pickle=False) as z:
                rgb=z['rgb']
                if rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8:
                    raise ValueError('Bad RGB')
                thumb=cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY),(64,48)).astype(np.float32)
                meta['_view_thumbnail']=(thumb-float(thumb.mean()))/max(10.,float(thumb.std()))
                meta['K'],meta['T_local_camera']=z['K'],valid_transform(z['T_local_camera'])
            frames.append(dict(meta,**descriptors(evidence,meta)))
    @lru_cache(maxsize=8)
    def pixels(key):
        if key not in seen:
            raise ValueError('Unknown frame')
        with np.load(evidence/f'frame-{key}.npz',allow_pickle=False) as z:
            rgb,dep=z['rgb'],z['depth']
        if dep.shape!=rgb.shape[:2] or dep.dtype!=np.float32:
            raise ValueError('Invalid registered depth')
        return rgb,dep
    ordered=sorted(frames,key=lambda f:(f['received_monotonic'],f['id']))
    # A capture can arrive before the final dwell ends and be *retained*
    # after the score has frozen. Replay only the frozen retained prefix.
    n=score['coverage']['keyframes']
    if type(n) is not int or not 0<n<=len(ordered):
        raise ValueError('Frozen retained prefix does not reconcile with capture inventory')
    return score['run_id'],saved['config'],ordered[:n],pixels


class Replay(Backend):
    def __init__(self,config,pixels,follow,check_cap,visual=False,through_terminal=False):
        super().__init__(config)
        self.pixels,self.follow,self.remaining = pixels,follow,check_cap
        self.attempts,self.follow_spent,self.accepted = [],{},[]
        self.visual,self.orb,self.cheap_comparisons=visual,{},0
        self.through_terminal,self.activation_changes=through_terminal,[]

    def _rebuild_submap(self,submap):
        # Rendering a cloud is outside the causal decision path. _optimize()
        # updates every keyframe and submap world pose before calling this.
        pass

    def visual_job(self):
        # Generic appearance exploration, also before a first match. Reduce
        # redundant stationary targets to give other viewpoints a turn. A
        # small homography vote orders candidates only; the independent full
        # RGB-D check runs on the original images without any homography seed.
        q=next(reversed(self.keyframes.values()))
        targets=[f for f in self.keyframes.values() if f['robot_id']!=q['robot_id'] and
                 f['feature_space_id']==q['feature_space_id'] and
                 pair_key(q['id'],f['id']) not in self.verification_schedule.checked]
        def cell(f):
            pose=f['T_local_camera']
            return tuple(np.rint(pose[:3,3]/.20).astype(int))+tuple(np.rint(pose[:3,2]*8).astype(int))
        targets.sort(key=lambda f:(-max(self._scores(q,f).values(),default=0.),f['id']))
        cells={}
        for f in targets:
            cells.setdefault(cell(f),f)
        def features(f):
            if f['id'] not in self.orb:
                g=cv2.cvtColor(self.pixels(f['id'])[0],cv2.COLOR_BGR2GRAY)
                g=cv2.resize(g,(384,216),interpolation=cv2.INTER_AREA)
                pts,desc=cv2.ORB_create(nfeatures=500,fastThreshold=10).detectAndCompute(g,None)
                self.orb[f['id']]=np.array([p.pt for p in pts],dtype=np.float32),desc
            return self.orb[f['id']]
        points,desc=features(q); best=None
        if len(points)<8:
            return None
        for f in list(cells.values())[:16]:
            other,od=features(f)
            if len(other)<8:
                continue
            self.cheap_comparisons+=1
            pairs=cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(desc,od,k=2)
            good=sorted((m for pair in pairs if len(pair)==2 for m,n in [pair] if m.distance<.8*n.distance),
                        key=lambda m:m.distance)
            unique={}
            for m in good:
                unique.setdefault(m.trainIdx,m.queryIdx)
            if len(unique)<8:
                continue
            p=points[list(unique.values())]; t=other[list(unique)]
            _,mask=cv2.findHomography(p,t,cv2.RANSAC,2.5,maxIters=200,confidence=.98)
            if mask is None:
                continue
            keep=mask.reshape(-1)!=0
            # Repetition confined to one region should yield fewer votes.
            coverage=min(len(np.unique((pix[keep]/[96,72]).astype(int),axis=0)) for pix in (p,t))
            rank=(-int(keep.sum())*min(4,coverage),f['id'])
            if best is None or rank<best[0]:
                best=rank,f
        if best:
            f=best[1]
            return self._proposal(q,f,self._scores(q,f),'cheap_visual_exploration')

    def witness_job(self):
        # A finite number of independent predictions per first-stage edge,
        # including wrong ones. A predicted overlap can only buy a check, never
        # a vote. Rank by small viewing-angle change and short camera baseline,
        # computed using the UNCONFIRMED transform and local capture-time poses.
        for edge in reversed(list(self.constraints.values())[-4:]):
            if self.follow_spent.get(edge['id'],0)>=8:
                continue
            a0,b0=[self.keyframes[edge[k]] for k in ('source_frame','target_frame')]
            def options(origin):
                ids=self.sessions[origin['source_id']]['keyframe_ids'][-32:]
                return [(self.keyframes[i],self._distinct_views(self.keyframes[i],origin)) for i in ids]
            aa,bb=options(a0),options(b0)
            L=edge['T_targetlocal_sourcelocal']
            best=None
            for a,da in aa:
                pose=L@a['T_local_camera']
                for b,db in bb:
                    if (not(da or db) or pair_key(a['id'],b['id']) in self.verification_schedule.checked
                            or a['feature_space_id']!=b['feature_space_id']):
                        continue
                    bp=b['T_local_camera']
                    dot=float(pose[:3,2]@bp[:3,2])
                    dist=float(np.linalg.norm(pose[:3,3]-bp[:3,3]))
                    if dot<.5 or dist>3:
                        continue
                    rank=(1-dot+dist/3.,a['id'],b['id'])
                    if best is None or rank<best[0]:
                        best=(rank,a,b)
            if best:
                _,a,b=best
                self.follow_spent[edge['id']]=self.follow_spent.get(edge['id'],0)+1
                return self._proposal(a,b,self._scores(a,b),'local_pose_witness')
        return None

    def _check_candidate(self,candidate,basis):
        if self.remaining<=0 or (self.accepted and not self.through_terminal):
            return False
        if self.follow and self.slot==1:
            witness=self.witness_job()
            if witness:
                candidate,basis=witness,'local_pose_witness'
            elif self.visual:
                other=self.visual_job()
                if other:
                    candidate,basis=other,'cheap_visual_exploration'
        a,b=(self.keyframes[candidate[k]] for k in ('source','target'))
        # Byte loader is independent of ranking and bounded in RAM.
        for f in (a,b):
            if 'rgb' not in f:
                f['rgb'],f['depth']=self.pixels(f['id'])
        try:
            t=time.perf_counter()
            checked=super()._check_candidate(candidate,basis)
        finally:
            if not self.config['witness_search']:
                for f in (a,b):
                    f.pop('rgb',None); f.pop('depth',None)
        if checked:
            self.slot+=1; self.remaining-=1
            self.attempts.append(dict(source=a['id'],target=b['id'],basis=basis,mode=candidate['verification_mode'],
                                      receipt_index=self.index,wall_s=time.perf_counter()-t))
            active=[k for k,e in self.constraints.items() if e.get('active') and e['kind']=='loop']
            if active!=self.accepted:
                self.activation_changes.append(dict(receipt_index=self.index,checks=len(self.attempts),
                    added=sorted(set(active)-set(self.accepted)),removed=sorted(set(self.accepted)-set(active))))
            self.accepted=active
        return checked

    def run(self,frames):
        started=time.perf_counter()
        for self.index,original in enumerate(frames,1):
            if self.remaining<=0 or (self.accepted and not self.through_terminal):
                break
            f=dict(original)
            if self.config['witness_search']:
                # Production overlap ranking examines retained measured RGB-D.
                f['rgb'],f['depth']=self.pixels(f['id'])
            self.keyframes[f['id']]=f
            sid,robot=f['source_id'],f['robot_id']
            self.robots[robot]=sid
            if self.reference_session is None:
                self.reference_session=sid
            session=self.sessions.setdefault(sid,dict(keyframe_ids=[],submap_ids=[]))
            session['keyframe_ids'].append(f['id'])
            if f['submap_id'] not in self.submaps:
                local=f['T_local_camera']
                previous=self.submaps[session['submap_ids'][-1]] if session['submap_ids'] else None
                world=(previous['T_world_submap']@np.linalg.inv(previous['T_local_submap'])@local
                       if previous else local.copy())
                self.submaps[f['submap_id']]=dict(id=f['submap_id'],source_id=sid,T_local_submap=local,
                    T_world_submap=world,aligned=previous['aligned'] if previous else sid==self.reference_session,
                    keyframe_ids=[])
                session['submap_ids'].append(f['submap_id'])
            self.submaps[f['submap_id']]['keyframe_ids'].append(f['id'])
            self.slot=0
            self._retrieve(f)
            if self.through_terminal:
                self._optimize()
                self.revision+=1
        attempts={pair_key(a['source'],a['target']):a for a in self.attempts}
        edges = [dict(source=e['source_frame'],target=e['target_frame'],source_s=self.keyframes[e['source_frame']]['stamp_ns']/1e9,
                      target_s=self.keyframes[e['target_frame']]['stamp_ns']/1e9, measurement=e['T_targetcamera_sourcecamera'].tolist(),
                      check=attempts[pair_key(e['source_frame'],e['target_frame'])],
                      active=e['active'], id=e['id'], comparison=e.get('corroboration_check')) for e in self.constraints.values()]
        return dict(received=len(self.keyframes),checks=len(self.attempts),active=len(self.accepted),
                    through_terminal=self.through_terminal,activation_changes=self.activation_changes,
                    follow_checks=sum(a['basis'] in ('local_pose_witness','independent_overlap_search') for a in self.attempts),
                    visual_checks=sum(a['basis']=='cheap_visual_exploration' for a in self.attempts),
                    lightweight_comparisons=self.cheap_comparisons,
                    perspective_slots=sum(a['mode']=='perspective' for a in self.attempts),
                    full_verifier_wall_s=round(sum(a['wall_s'] for a in self.attempts),3),replay_wall_s=round(time.perf_counter()-started,3),
                    verified=edges)


def grade(result,truth_path,run_id):
    truth=load_json(truth_path,1024**2)
    if truth['run_id']!=run_id:
        raise ValueError('Wrong run truth')
    activated={k for change in result['activation_changes'] for k in change['added']}
    grades={'verified':[],'ever_active':[],'terminal_active':[]}
    for edge in result['verified']:
        a,b=(truth['frames'].get(edge[k]) for k in ('source','target'))
        T=np.array(edge.pop('measurement'))
        if a and b:
            d,yaw=error(T,np.linalg.inv(valid_transform(b['T_world_camera']))@valid_transform(a['T_world_camera']))
            edge.update(error_m=d,error_deg=yaw,correct=d<=.1 and yaw<=5.)
        outcome=('correct' if edge['correct'] else 'wrong') if 'correct' in edge else 'unscored'
        grades['verified'].append(outcome)
        if edge['id'] in activated:
            grades['ever_active'].append(outcome)
        if edge['active']:
            grades['terminal_active'].append(outcome)
    result['grading']={k:{s:xs.count(s) for s in ('correct','wrong','unscored')} for k,xs in grades.items()}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('evidence',type=Path);p.add_argument('--score-truth',type=Path)
    p.add_argument('--arm',choices=['baseline','witness','visual-witness','production-witness'],default='production-witness')
    p.add_argument('--through-terminal',action='store_true',help='Continue after activation with the native graph solver.')
    p.add_argument('--check-cap',type=int,default=256)
    args=p.parse_args()
    if not 1<=args.check_cap<=512:
        p.error('check cap must be 1–512')
    cv2.setNumThreads(1)
    run,cfg,frames,pixels=read_inputs(args.evidence)
    config=dict(cfg,shadow_mode=False,perspective_checks=True,witness_search=args.arm=='production-witness',verifications_per_keyframe=2)
    result=Replay(config,pixels,args.arm in ('witness','visual-witness'),args.check_cap,
                  args.arm=='visual-witness',args.through_terminal).run(frames)
    if args.score_truth:
        grade(result,args.score_truth,run)
    print(json.dumps(dict(run_id=run,arm=args.arm,available=len(frames),check_cap=args.check_cap,**result),indent=2,allow_nan=False))
