"""Read-only CLIP query over retained, confirmed-world *measured* surfaces."""
from collections import defaultdict
import numpy as np


POINT_BUDGET = 12000
RANK_LIMIT = 24


def _sample(rows, n):
    if len(rows)<=n:return rows
    indices=np.linspace(0,len(rows)-1,n,dtype=int)
    return rows[indices] if isinstance(rows,np.ndarray) else [rows[int(i)] for i in indices]


def score_map_query(frames, world_poses, shared_tables, text_vector, mode):
    """Caller validates model space/session/revision. Never invent scores for RGB-only map points."""
    if mode not in ('heatmap','entities'):raise ValueError('Unknown map query mode')
    q=np.asarray(text_vector,dtype=np.float32)
    norm=np.linalg.norm(q)
    if q.ndim!=1 or not q.size or not np.isfinite(norm) or norm<1e-8:raise ValueError('Invalid CLIP text embedding')
    q=q/norm
    geom=defaultdict(list); owner_sightings=defaultdict(lambda: defaultdict(list))
    owner_members=defaultdict(set); source_frames=defaultdict(set)
    valid_surfaces=0
    for f in frames:
        fid=f['id']; robot,session=f['robot_id'],f['session_id']
        pose=np.asarray(world_poses.get(fid))
        if pose.shape!=(4,4) or not np.isfinite(pose).all():continue
        owners=defaultdict(list)
        for s in f.get('surfaces',()):
            raw=s.get('entity_id')
            if mode=='entities' and raw is None:continue
            v=np.asarray(s.get('clip'),dtype=np.float32)
            if v.shape!=q.shape:continue
            vn=np.linalg.norm(v)
            if not np.isfinite(vn) or vn<1e-8:continue
            xyz=np.asarray(s.get('points_camera',()))
            if xyz.ndim!=2 or xyz.shape[1]!=3:continue
            p=xyz[np.isfinite(xyz).all(axis=1)&(xyz[:,2]>0)]
            if not len(p):continue
            score=float(np.clip(q@v/vn,-1,1)); key=None
            if raw is not None:
                lid=str(raw); shared=shared_tables.get(robot,{}).get(lid)
                key=('shared',shared) if shared else ('local',robot,session,lid)
                owners[key].append(score);owner_members[key].add((robot,session,lid))
                source_frames[key].add(fid)
            # Hold references only; transform the points ultimately selected for display.
            geom[fid].append((pose,p,score,key))
            valid_surfaces+=1
        for key,vals in owners.items():owner_sightings[key][(robot,session)].append(float(np.mean(vals)))
    # A split into many masks in one frame is still ONE observation. A robot
    # with twenty repeated captures doesn't outvote the other robot's one view.
    owner_scores={k:float(np.mean([np.mean(per_robot) for per_robot in src.values()]))
                  for k,src in owner_sightings.items()}
    ranking=sorted(owner_scores,key=lambda k:(-owner_scores[k],k))[:RANK_LIMIT]
    ranked=set(ranking); entities=[]
    for i,k in enumerate(ranking):
        ms=sorted(owner_members[k])
        entities.append(dict(rank=i+1,shared_id=k[1] if k[0]=='shared' else None,
            local_id=ms[0][2] if k[0]=='local' else None,score=round(owner_scores[k],5),
            members=[dict(robot_id=r,session_id=s,local_id=lid) for r,s,lid in ms],
            captures=len(source_frames[k])))
    selected={fid:[row for row in rows if mode=='heatmap' or row[3] in ranked] for fid,rows in geom.items()}
    selected={k:v for k,v in selected.items() if v}
    points=[]; scores=[]
    for i,(fid,rows) in enumerate(sorted(selected.items())):
        per=POINT_BUDGET//len(selected)+int(i<POINT_BUDGET%len(selected))
        rows=_sample(rows,per)
        for j,(pose,p,raw,key) in enumerate(rows):
            budget=per//len(rows)+int(j<per%len(rows))
            color_score=raw if mode=='heatmap' else owner_scores[key]
            sample=_sample(p,budget)@pose[:3,:3].T+pose[:3,3]
            points.extend(np.column_stack((sample,np.full(len(sample),color_score))).round(5).tolist())
            scores.append(color_score)
    return dict(method=('measured_surface_clip_cosine' if mode=='heatmap' else 'entity_clip_capture_balanced'),
                points=points,entities=entities if mode=='entities' else [],capture_count=len(selected),
                scored_surfaces=valid_surfaces,eligible_entities=len(owner_scores),point_budget=POINT_BUDGET,
                color_scale=[0.,.4],score_min=min(scores,default=None),score_max=max(scores,default=None))
