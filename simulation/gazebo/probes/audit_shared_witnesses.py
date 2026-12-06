"""Compare exact dashboard witness samples with independent simulated instance truth."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
from urllib.request import urlopen

import cv2
import numpy as np
from score_entities import APP, BACKGROUND, POLICY, classify, surface_votes
from object_truth import ObjectTruth


def selected(m):
    views=m['views']
    return next((v for v in views if v['projected_points'] and v['frame_id'] in (m.get('distinct_pair') or [])),
                next((v for v in views if v['projected_points']),views[0] if views else None))


def link_class(a,b):
    if None in (a,b): return 'unscored'
    if a!=b: return 'different'
    return 'structure_only' if a==BACKGROUND else 'same_object'


def index_live(run):
    def get(path):
        with urlopen('http://127.0.0.1:8767/api/'+path,timeout=10) as r: return json.load(r)
    state=get('state')
    if state.get('simulation_evaluation',{}).get('run_id')!=run: raise ValueError('Live simulation run mismatch')
    links={}
    for link in state['entity_links']:
        lid=link['id']
        if not re.fullmatch('[a-f0-9]{20}',lid): raise ValueError('Invalid link id')
        d=get('identity/'+lid)
        if (link['members'] != [m['id'] for m in d['members']] or
            (link['state'],link['compatible_current']) != (d['state'],d['compatible_current'])):
            raise ValueError('Identity state changed; retry')
        links[lid]=d
    return dict(run_id=run,revision=state['revision'],links=links)


def analyze(sim,index,out):
    run=sim.name
    truth=json.loads((sim/'probe-keyframe-truth.json').read_text())
    if not re.fullmatch(r'\d{8}-\d{6}-\d+',run) or truth['run_id']!=run or index['run_id']!=run:
        raise ValueError('Run identity mismatch')
    folder=APP/'.runtime'/'collaboration'/('benchmark-'+run)/'evidence'
    oracle=ObjectTruth.from_sdf(sim/'world/crossmaps_lab.sdf')
    labels={}
    def score(view,m,thumb):
        key=view['frame_id']
        if not re.fullmatch('[a-f0-9]{20}',key): raise ValueError('Invalid capture id')
        with np.load(folder/f'frame-{key}.npz',allow_pickle=False) as f:
            meta=json.loads(str(f['metadata']))
            if (key,m['robot_id'],m['session_id'])!=(meta['id'],meta['robot_id'],meta['session_id']):
                raise ValueError('Witness provenance mismatch')
            ids=set(view['surface_ids'])
            pts=np.vstack([f[f's{i}_points_camera'] for i,s in enumerate(meta['surfaces'])
                           if s['local_id'] in ids and s['quality']>=.3])
            K=f['K']; rec=truth['frames'].get(key)
            label,kind,votes=None,'outside_terminal_truth',Counter()
            if rec:
                if rec['robot']!=m['robot_id'] or rec['stamp_ns']!=meta['stamp_ns']: raise ValueError('Optical pose mismatch')
                depth=f['depth']; st=POLICY['stride']
                if key not in labels: labels[key]=oracle.label(depth,K,np.asarray(rec['T_world_camera']),stride=st)
                votes=surface_votes(pts,depth,K,labels[key],oracle.instances,st)
                label,kind=classify(votes,len(pts))
            image=None
            if thumb:
                image=f['rgb'].copy()
                p=pts[np.isfinite(pts).all(axis=1)&(pts[:,2]>0)]
                xy=np.rint((p@K.T)[:,:2]/p[:,2:]).astype(int)
                for x,y in xy: cv2.circle(image,(x,y),3,(20,28,29),-1)
                for x,y in xy: cv2.circle(image,(x,y),2,(43,235,249),-1)
                image=cv2.resize(image,(480,270),interpolation=cv2.INTER_AREA)
            return dict(frame=key,seq=meta['seq'],surface_ids=sorted(ids),label=label,kind=kind,
                        support=len(pts),votes=dict(votes.most_common())),image
    rows=[]; sheet=[]
    for i,(lid,d) in enumerate(index['links'].items(),1):
        status='effective' if d['merged'] else 'suspended' if d['active'] else 'proposed'
        members=[]; cards=[]
        for m in sorted(d['members'],key=lambda x:x['robot_id']):
            pick=selected(m); obs=[]; image=display=None
            for v in m['views']:
                x,img=score(v,m,v is pick); obs.append(x)
                if v is pick: image,display=img,x
            counts=Counter(x['label'] for x in obs if x['label'] is not None)
            top,n=counts.most_common(1)[0] if counts else (None,0)
            if counts and n/sum(counts.values())<.7: top=None
            members.append(dict(robot=m['robot_id'],entity=m['local_id'],id=m['id'],selected=display,
                                all_views=obs,frame_votes=dict(counts),majority=top))
            card=np.full((332,480,3),25,np.uint8)
            if image is not None: card[60:330]=image
            caption=f"{i}. {lid[:6]} | {status} | {m['robot_id']} ID {m['local_id']}"
            name=(display['label'] or display['kind']) if display else 'no image'
            for y,txt in [(23,caption),(48,'Capture truth: '+name)]:
                cv2.putText(card,txt,(7,y),cv2.FONT_HERSHEY_SIMPLEX,.45,(210,233,246),1,cv2.LINE_AA)
            cards.append(card)
        rows.append(dict(id=lid,status=status,compatible=d['compatible_current'],dino=d['dino'],members=members,
            default_outcome=link_class(*[(m['selected'] or {}).get('label') for m in members]),
            all_views_outcome=link_class(*[m['majority'] for m in members])))
        sheet.append(np.hstack(cards))
        if len(sheet)==3 or i==len(index['links']):
            if not cv2.imwrite(str(out/f'witness-pairs-{(i-1)//3+1}.jpg'),np.vstack(sheet)):
                raise OSError('Could not write contact sheet')
            sheet=[]
    return dict(run_id=run,revision=index['revision'],links=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('sim',type=Path); p.add_argument('output',type=Path)
    p.add_argument('--index',type=Path,help='Reuse the read-only inspector snapshot instead of contacting localhost')
    a=p.parse_args()
    if a.output.exists() and any(a.output.iterdir()): raise ValueError('Pass new or empty output directory')
    a.output.mkdir(parents=True,exist_ok=True)
    index=json.loads(a.index.read_text()) if a.index else index_live(a.sim.name)
    (a.output/'witness-index.json').write_text(json.dumps(index,indent=2)+'\n')
    report=analyze(a.sim,index,a.output)
    (a.output/'audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for r in report['links']:
        print(r['id'][:6],r['status'],r['compatible'],r['default_outcome'],
              [(m['selected'] or {}).get('label') or (m['selected'] or {}).get('kind') for m in r['members']],r['all_views_outcome'])
