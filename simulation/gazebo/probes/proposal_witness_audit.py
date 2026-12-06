"""Read-only audit of the objects highlighted by the shared-entity inspector.

The user's default two images, the full set of witness frames, and the set of
effective terminal identities are three different samples. This probe never
creates or accepts links. It will not replace a missing ground-truth pose with
the map's estimate or a later parked pose. Sources after the terminal sample
can still be inspected visually.
"""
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


def selected(member):
    views = member['views']
    for v in views:
        if v['projected_points'] and v['frame_id'] in (member.get('distinct_pair') or ()):
            return v
    return next((v for v in views if v['projected_points']), views[0] if views else None)


def link_class(a, b):
    if a is None or b is None:
        return 'unscored'
    if a == b:
        return 'structure_only' if a == BACKGROUND else 'same_object'
    return 'different'


def read_live(run_id):
    def get(path):
        with urlopen('http://127.0.0.1:8767/api/' + path, timeout=10) as handle:
            return json.load(handle)
    state = get('state')
    if state.get('simulation_evaluation', {}).get('run_id') != run_id:
        raise ValueError('Dashboard is not running this simulation')
    links = {}
    for link in state['entity_links']:
        lid=link['id']
        if not re.fullmatch('[a-f0-9]{20}',lid):
            raise ValueError('Unexpected link ID')
        detail=get('identity/'+lid)
        # Do not compare a state snapshot with an inspector from a changed run.
        if (link['members'] != [m['id'] for m in detail['members']] or
                (link['state'],link['compatible_current']) != (detail['state'],detail['compatible_current'])):
            raise ValueError('Identities changed during export; retry')
        links[lid] = {**detail, 'dino':link['dino']}
    return dict(run_id=run_id, revision=state['revision'], links=links)


def analyze(sim, evidence_index, dest):
    run=sim.name
    truth=json.loads((sim/'probe-keyframe-truth.json').read_text())
    if not re.fullmatch(r'\d{8}-\d{6}-\d+',run) or truth.get('run_id') != run or evidence_index['run_id'] != run:
        raise ValueError('Capture truth/dashboard/run mismatch')
    folder=APP/'.runtime'/'collaboration'/('benchmark-'+run)/'evidence'
    oracle=ObjectTruth.from_sdf(sim/'world/crossmaps_lab.sdf')
    score_cache={}

    def score_view(frame_key, member, view, thumb=False):
        if not re.fullmatch(r'[a-f0-9]{20}',frame_key):
            raise ValueError('Invalid frame key')
        with np.load(folder/f'frame-{frame_key}.npz',allow_pickle=False) as f:
            meta=json.loads(str(f['metadata']))
            if (frame_key,member['robot_id'],member['session_id'])!=(meta['id'],meta['robot_id'],meta['session_id']):
                raise ValueError('Witness source mismatch')
            ids=set(view['surface_ids'])
            points=np.vstack([f[f's{i}_points_camera'] for i,s in enumerate(meta['surfaces']) if s['local_id'] in ids and s['quality']>=.3])
            K=f['K']
            rec=truth['frames'].get(frame_key)
            label,kind,votes=None,'outside_terminal_truth',Counter()
            if rec is not None:
                if rec['robot']!=member['robot_id'] or rec['stamp_ns']!=meta['stamp_ns']:
                    raise ValueError('Capture-time truth mismatch')
                depth=f['depth']
                if frame_key not in score_cache:
                    score_cache[frame_key]=oracle.label(depth,K,np.asarray(rec['T_world_camera']),stride=POLICY['stride'])
                votes=surface_votes(points,depth,K,score_cache[frame_key],oracle.instances,POLICY['stride'])
                label,kind=classify(votes,len(points))
            image=None
            if thumb:
                image=f['rgb'].copy()
                p=points[np.isfinite(points).all(axis=1)&(points[:,2]>0)]
                xy=np.rint((p@K.T)[:,:2]/p[:,2:]).astype(int)
                for x,y in xy:
                    cv2.circle(image,(x,y),3,(20,28,29),-1)
                for x,y in xy:
                    cv2.circle(image,(x,y),2,(43,235,249),-1)
                image=cv2.resize(image,(480,270),interpolation=cv2.INTER_AREA)
            return dict(frame=frame_key, seq=meta['seq'], surface_ids=sorted(ids), label=label, kind=kind,
                        support=len(points), votes=dict(votes.most_common())),image

    rows=[]; sheet=[]
    for idx,(lid,link) in enumerate(evidence_index['links'].items(),1):
        status='effective' if link['merged'] else 'suspended' if link['active'] else 'proposed'
        members=[]; cards=[]
        for member in sorted(link['members'],key=lambda m:m['robot_id']):
            preferred=selected(member)
            observations=[]; highlighted=None; pick=None
            for view in member['views']:
                default=preferred is not None and view['frame_id']==preferred['frame_id']
                scored,img=score_view(view['frame_id'],member,view,thumb=default)
                observations.append(scored)
                if default: highlighted,pick=img,scored
            counts=Counter(o['label'] for o in observations if o['label'] is not None)
            majority,c=counts.most_common(1)[0] if counts else (None,0)
            if counts and c/sum(counts.values())<.7: majority=None
            members.append(dict(robot=member['robot_id'],entity=member['local_id'],id=member['id'],
                                selected=pick,all_views=observations,frame_votes=dict(counts),majority=majority))
            if highlighted is None: highlighted=np.zeros((270,480,3),np.uint8)
            canvas=np.full((333,480,3),24,np.uint8); canvas[60:330]=highlighted
            title=f"{idx}. {lid[:6]} | {status} | {member['robot_id']} ID {member['local_id']}"
            cv2.putText(canvas,title,(7,23),cv2.FONT_HERSHEY_SIMPLEX,.48,(230,240,240),1,cv2.LINE_AA)
            annotated=(pick['label'] or pick['kind']) if pick else 'no image'
            cv2.putText(canvas,f"Capture truth: {annotated}",(7,48),cv2.FONT_HERSHEY_SIMPLEX,.44,(150,224,245),1,cv2.LINE_AA)
            cards.append(canvas)
        rows.append(dict(id=lid,state=status,compatible=link['compatible_current'],dino=link['dino'],members=members,
            default_outcome=link_class(*[(m['selected'] or {}).get('label') for m in members]),
            all_views_outcome=link_class(*[m['majority'] for m in members])))
        sheet.append(np.hstack(cards))
        if len(sheet)==3 or idx==len(evidence_index['links']):
            cv2.imwrite(str(dest/f'witness-pairs-{(idx-1)//3+1}.jpg'),np.vstack(sheet),[cv2.IMWRITE_JPEG_QUALITY,92])
            sheet=[]
    return dict(run_id=run,revision=evidence_index['revision'],links=rows,
                note='Frame votes classify actual inspector support using the original capture and independent optical truth. Unlabelled or post-terminal images are not errors. All-views votes weight classified capture labels equally; not dense mask IoU.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sim',type=Path)
    parser.add_argument('output',type=Path,help='New or empty report directory outside the original recording.')
    parser.add_argument('--index',type=Path,help='Replay a previously captured witness index instead of reading the live dashboard.')
    args=parser.parse_args()
    dest=args.output.resolve()
    if dest.exists() and any(dest.iterdir()): raise ValueError('Refusing to replace existing outputs')
    if dest==args.sim.resolve() or args.sim.resolve() in dest.parents or (APP/'.runtime').resolve() in dest.parents:
        raise ValueError('Audit output must not be inside original recording or simulator run')
    dest.mkdir(parents=True,exist_ok=True)
    index=json.loads(args.index.read_text()) if args.index else read_live(args.sim.name)
    (dest/'witness-index.json').write_text(json.dumps(index,indent=2,allow_nan=False)+'\n')
    report=analyze(args.sim,index,dest)
    (dest/'witness-audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for row in report['links']:
        print(row['id'],row['state'],row['compatible'],row['default_outcome'],
              [m['selected']['label'] or m['selected']['kind'] for m in row['members']],row['all_views_outcome'])

if __name__=='__main__':
    main()
