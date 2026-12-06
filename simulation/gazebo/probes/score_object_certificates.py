"""Integrated fixed-capture counterfactual on REAL source-local entity IDs.

Registration poses are those of the final checkpoint. This is not timing of
the live route. Ground truth is given only to the judge, after all decisions.
"""
from pathlib import Path
import argparse,copy,json,time

from replay_part_links import load_inputs, score_arm, audit_points, load_cohort
from replay_part_groups import APP, Backend, graph, fresh_backend
from collab_shared_ids import shared_camera_ids
from collab_shared_projection import projection_from_keyframe, render_shared_projection_with_ids


def render_pair(b,local_pair,out):
    import cv2
    import numpy as np
    snap=b.snapshot(); sessions={r:b.sessions[s]['session_id'] for r,s in b.robots.items()}
    table={r:shared_camera_ids(snap,r,s,sessions) for r,s in sessions.items()}
    pair=dict(zip(('rover_a','rover_b'),local_pair))
    shared={table[r].get(e) for r,e in pair.items()}
    if None in shared or len(shared)!=1:
        raise ValueError('Selected camera labels do not share an effective canonical ID.')
    gid=shared.pop()
    group=next(g for g in snap['global_entities'] if g['id']==gid)
    link=next(l for l in b.entity_links.values() if set(l['members'])=={m['id'] for m in group['members']})
    frames=link['capture_examples'][0]['frames']
    panels=[]
    for f in sorted((b.keyframes[fid] for fid in frames),key=lambda f:f['robot_id']):
        r=f['robot_id']; e=pair[r]; frame=projection_from_keyframe(f,0)
        image,visible,truncated=render_shared_projection_with_ids(frame,table[r])
        if gid not in visible or truncated:raise RuntimeError('Shared ID not visible in requested witness JPEG')
        im=cv2.imdecode(np.frombuffer(image,np.uint8),cv2.IMREAD_COLOR)
        w=im.shape[1]
        header=np.full((58,w,3),24,np.uint8)
        cv2.putText(header,f"{r}    Local E{e} -> Shared {gid}",(15,36),cv2.FONT_HERSHEY_SIMPLEX,.85,(230,230,230),2,cv2.LINE_AA)
        panels.append(np.vstack([header,im]))
    sheet=np.vstack(panels)
    # Never alter recording input or overwrite an existing derived artifact.
    encoded=cv2.imencode('.jpg',sheet,[cv2.IMWRITE_JPEG_QUALITY,90])[1]
    with out.open('xb') as stream:stream.write(encoded.tobytes())
    return dict(shared_id=gid,visible_in_both_rendered_jpegs=True,local=pair,frames=frames)


def experiment(d,*,local_pair=None,image=None):
    b,frames,memberships=load_inputs(d)
    terminal=json.loads((d/'probe-keyframe-truth.json').read_bytes()).get('identity_snapshot')
    seeds={'fresh':{}}
    if terminal is not None:
        if terminal['run_id']!=d.name or terminal['sample']!='terminal':raise ValueError('Terminal snapshot mismatch')
        seeds['seeded']={e['id']:e for e in terminal['entity_links']}
    arms={};photo=None
    for seed,links in seeds.items():
        for enabled in (False,True):
            mode=seed+('_rgbd' if enabled else '_control')
            arm=fresh_backend(b)
            arm.config=dict(b.config,entity_view_diversity=True,object_rgbd_certificates=enabled)
            arm.entity_links=copy.deepcopy(links)
            start=time.perf_counter();arm._update_entities();elapsed=time.perf_counter()-start
            arms[mode]=dict(snapshot=graph(arm,d.name,mode),elapsed_s=round(elapsed,3))
    if image is not None:
        # Serve the view just as the replay dashboard does, including the
        # checkpoint's current sessions and persistent global ID registry.
        full=Backend.replay(APP/'.runtime'/'collaboration'/('benchmark-'+d.name)/'evidence',
                            config={'entity_view_diversity':True,'object_rgbd_certificates':True})
        photo=render_pair(full,local_pair,image)
    cohort=load_cohort(d,physical_surfaces=True)
    points=audit_points(d,frames,arms,physical_surfaces=True)
    summary={}
    for mode,result in arms.items():
        scored=score_arm(cohort,memberships,result,points)
        summary[mode]=dict(**scored['accepted'],elapsed_s=result['elapsed_s'],
            mixed=sum(any(e['neighbor_spill'] for e in l['witness']['endpoints'])
                      for l in scored['links'] if l['effective']))
    return dict(run=d.name,frames=len(frames),summary=summary,photo=photo)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('runs',nargs='+',type=Path)
    p.add_argument('--render-pair',nargs=2,metavar=('LOCAL_A','LOCAL_B'))
    p.add_argument('--image',type=Path,help='New derived JPEG outside recordings, only when rendering a pair.')
    args=p.parse_args()
    if bool(args.render_pair)!=bool(args.image) or (args.image and (len(args.runs)!=1 or '.runtime' in args.image.resolve().parts)):
        p.error('Use --render-pair and --image together on one run, with an output outside .runtime.')
    for d in args.runs:print(json.dumps(experiment(d,local_pair=args.render_pair,image=args.image),indent=2),flush=True)
