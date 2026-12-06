"""Read-only test of independent cross-camera registrations; never mutates a map.

Select candidate pairs by appearance and fit on RGB-D SIFT features. Test each
fit on other image cells and a separate lattice of coloured measured depths.
Compare with the saved graph and native loop evidence ONLY AFTER prediction.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np

from replay_part_links import load_inputs
from dense_registration_gate import prepare, _world, _reproject
from collab_geometry import pose_delta, ransac_rigid, rigid_fit


def estimate(a,b,ia,ib):
    xy=(a['uv'][ia]/a['shape']*[5,4]).astype(int)
    test=(xy[:,0]+2*xy[:,1])%3==0
    if min(test.sum(),(~test).sum())<5:return None
    p,q=a['xyz'][ia],b['xyz'][ib]
    fit=ransac_rigid(p[~test],q[~test],threshold=.055,iterations=110,min_inliers=8)
    if not fit['ok'] or fit['inlier_ratio']<.60:return None
    T=fit['T_target_source']
    err=np.linalg.norm(_world(p,T)-q,axis=1)
    ok=err<.065
    if np.sum(ok&test)<5 or np.mean(ok[test])<.65:return None
    for f,idx in ((a,ia),(b,ib)):
        uv=f['uv'][idx][ok]/f['shape']
        if len(np.unique((uv*[4,3]).astype(int),axis=0))<4 or np.ptp(uv,axis=0).max()<.35:return None
    # Never refine geometry on separately tested cells.
    photo=[_reproject(a,b,T,np.eye(4)),_reproject(b,a,np.linalg.inv(T),np.eye(4))]
    if min(v[1] for v in photo)<38 or min(v[0] for v in photo)<.73:return None
    return dict(a=a['id'],b=b['id'],T=T,count=int(ok.sum()),hold=int(np.sum(ok&test)),
                photo=min(v[0] for v in photo),rmse=float(np.sqrt(np.mean(err[ok&test]**2))))


def distances(poses,sa,sb,A,B):
    return [pose_delta(poses[p],poses[q]) for p,q in ((sa,A),(sb,B))]


def propagate(poses,p,a,b):
    return np.linalg.inv(poses[b])@poses[p['b']]@p['T']@np.linalg.inv(poses[p['a']])@poses[a]


def predict(query,witnesses,poses):
    """Leave both query endpoints out. Must have independent, consistent sources."""
    a,b=query
    rows=[]
    for w in witnesses:
        if w['a']==a or w['b']==b:continue
        ds=distances(poses,w['a'],w['b'],a,b)
        if any(d>1.8 or r>1.2 for d,r in ds):continue
        T=propagate(poses,w,a,b)
        rows.append((sum(d+.4*r for d,r in ds),w,T))
    rows.sort(key=lambda row:row[0])
    for i,(_,u,T) in enumerate(rows):
        for _,v,S in rows[i+1:]:
            if any(u[r]==v[r] for r in ('a','b')):continue
            ds=distances(poses,u['a'],u['b'],v['a'],v['b'])
            if max(d+.3*r for d,r in ds)<.10:continue
            dt,dr=pose_delta(T,S)
            if dt>.085 or dr>np.deg2rad(3.):continue
            G=np.linalg.inv(poses[b])@poses[a];dt,dr=pose_delta(G,T)
            if dt>.5 or dr>np.deg2rad(14.):continue
            return T


def report(data):
    if not data:return dict(n=0)
    a=np.array(data);a[:,1]*=180/np.pi
    return dict(n=len(a),median=np.round(np.median(a,axis=0),3).tolist(),
                p90=np.round(np.percentile(a,90,axis=0),3).tolist(),
                worst=np.round(np.max(a,axis=0),3).tolist())


def experiment(d):
    backend,frames,_=load_inputs(d); lookup={f['id']:f for f in frames}
    poses={f['id']:backend.submaps[f['submap_id']]['T_world_submap']@f['T_submap_camera']
           for f in frames if backend.submaps[f['submap_id']]['aligned']}
    native=[]
    for c in backend.constraints.values():
        if c['kind']!='loop' or c['state']!='accepted' or not c['active']:continue
        a,b=c['source_frame'],c['target_frame'];T=np.asarray(c['T_targetcamera_sourcecamera'])
        if a not in poses or b not in poses:continue
        if lookup[a]['robot_id']!='rover_a':a,b,T=b,a,np.linalg.inv(T)
        native.append(dict(a=a,b=b,T=T))
    prepared=prepare([f for f in frames if f['id'] in poses]);fits=[]
    for a,b,ia,ib in prepared:
        row=estimate(a,b,ia,ib)
        if row is not None:fits.append(row)
    # All estimator outputs are frozen here. Query every cross-source pair,
    # then judge where estimated pose disagreement matters for meeting views.
    ids=[[f['id'] for f in frames if f['id'] in poses and f['robot_id']==r] for r in ('rover_a','rover_b')]
    hypotheses={};pool=[*native,*fits]
    for a in ids[0]:
        for b in ids[1]:
            dd,rr=pose_delta(poses[a],poses[b])
            if dd>4 or rr>1.8:continue
            fs=[predict((a,b),ss,poses) for ss in (native,fits,pool)]
            hypotheses[a,b]=fs
    truth={fid:np.array(x['T_world_camera']) for fid,x in json.loads((d/'probe-keyframe-truth.json').read_bytes())['frames'].items()}
    def err(a,b,T):return pose_delta(np.linalg.inv(truth[b])@truth[a],T)
    out={}
    for label,ws in (('native',native),('holdout_fit',fits)):
        out[label]=dict(direct=report([err(w['a'],w['b'],w['T']) for w in ws]),
                        graph=report([err(w['a'],w['b'],np.linalg.inv(poses[w['b']])@poses[w['a']]) for w in ws]),
                        fits=[dict(a=w['a'],b=w['b'],err=round(err(w['a'],w['b'],w['T'])[0],3),
                              graph_err=round(err(w['a'],w['b'],np.linalg.inv(poses[w['b']])@poses[w['a']])[0],3),
                              **{k:round(float(w[k]),3) for k in ('count','photo','rmse') if k in w}) for w in ws])
    for i,label in enumerate(('native','independent','both')):
        before=[];after=[];total=0;changed=[]
        for (a,b),vec in hypotheses.items():
            if np.linalg.norm(truth[a][:3,3]-truth[b][:3,3])>2.4 or truth[a][:3,2]@truth[b][:3,2]<.35:continue
            total+=1
            if vec[i] is None:continue
            da=err(a,b,np.linalg.inv(poses[b])@poses[a]);db=err(a,b,vec[i])
            before.append(da);after.append(db);changed.append(db[0]-da[0])
        out['crossfit_'+label]=dict(judge_candidates=total,graph=report(before),corrected=report(after),
                        worsened_5cm=sum(float(v)>.05 for v in changed),improved_5cm=sum(float(v)<-.05 for v in changed))
    return dict(run=d.name,frames=len(frames),appearance_candidates=len(prepared),results=out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--output',type=Path)
    args=p.parse_args();x=experiment(args.run.resolve());print(json.dumps(x,allow_nan=False),flush=True)
    if args.output:
        with args.output.open('x') as dst:json.dump(x,dst)
