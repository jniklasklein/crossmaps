"""Can new RGB-D silhouettes extend existing owners instead of adding competitors?

Source-local, causal replay. Seed a compact part only from unambiguous raw
owner containment in the current image, then extend that owner to missing
views after local 3-D, color and frozen-DINO agreement. No new E IDs. No
shared poses, previous run, Gazebo object names or truth in decisions.
"""
from collections import defaultdict
import argparse,json
from pathlib import Path
import cv2,numpy as np
from audit_contact_silhouettes import candidates
from part_cues import load_dense_dino
from replay_part_links import load_inputs
from replay_part_groups import graph
from score_rendezvous_registration import terminal_backend
from score_recorded_shared_ids import summarize
from score_entities import load_cohort
from collab_compact_parts import compact_support


def extend(frames):
    from collab_part_appearance import capture_dino
    model=load_dense_dino()
    out=[];history=defaultdict(list);added=0;seeded=0
    for f in frames:
        depth, K, bgr, pose=f['depth'],f['K'],f['rgb'],f['T_local_camera']
        g=depth[::4,::4];gsize=g.size;h,w=g.shape
        pos=pose[:3,3];rot=pose[:3,:3]
        stamp=f['stamp_ns'];old=[r for r in history[f['source_id']] if 0<stamp-r['stamp']<=30e9]
        dense=model.encode(np.ascontiguousarray(bgr[:,:,::-1]))
        surfaces=f['surfaces'];seen={str(s['entity_id']) for s in surfaces if s['entity_id'] is not None}
        owned={}
        for s in surfaces:
            if s.get('entity_id') is None:continue
            p=s['points_camera'];eid=str(s['entity_id'])
            uv=np.rint((p[:,:2]/p[:,2:]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]])/4).astype(int)
            valid=((uv>=0)&(uv<np.array([w,h]))).all(axis=1)
            x,y=uv.clip((0,0),(w-1,h-1)).T
            valid&=np.abs(g[y,x]-p[:,2])<.027+.008*p[:,2]
            bins=(y[valid]*w+x[valid]).astype(int)
            if len(bins):
                owned.setdefault(eid,[]).extend(bins)
        owned={k:np.unique(v) for k,v in owned.items() if len(v)>=4}
        fresh=[];patches=[];extensions=defaultdict(list)
        for pixels in candidates(bgr,depth)[:24]:
            v,u=np.unravel_index(pixels,g.shape);z=g[v,u]
            p=np.column_stack(((u*4-K[0,2])*z/K[0,0],(v*4-K[1,2])*z/K[1,1],z))
            p=np.ascontiguousarray(p[np.linspace(0,len(p)-1,min(150,len(p)),dtype=int)],np.float32)
            local=p@rot.T+pos;ctr=np.median(local,axis=0);extent=np.linalg.norm(np.ptp(np.quantile(local,[.05,.95],axis=0),axis=0))
            if not .065<extent<.65:continue
            d=capture_dino(dense,p,K)
            if d is None:continue
            color=np.median(bgr[v*4,u*4],axis=0)
            mask=np.zeros(gsize,bool);mask[pixels]=True
            claims=[]
            for eid,src in owned.items():
                n=np.count_nonzero(mask[src])
                if n>=3:claims.append((n/len(src),n,eid))
            claims.sort(reverse=True)
            if claims:
                inside,ct,eid=claims[0]
                # A subregion of a much bigger native segment does not seed
                # that object. And no competition is silently overruled.
                if ct<8 or inside<.65 or any(n>=max(3,.3*ct) for _,n,_ in claims[1:]):continue
                fresh.append(dict(eid=eid,stamp=stamp,ctr=ctr,p=local,extent=extent,color=color,d=d))
                continue
            rs=[]
            for r in old:
                if r['eid'] in seen or np.linalg.norm(r['ctr']-ctr)>.06+.05*extent:continue
                if min(extent,r['extent'])/max(extent,r['extent'])<.65:continue
                app=float(d@r['d'])
                if app<.82 or np.linalg.norm(color-r['color'])>35:continue
                dd=np.sum((local[:,None]-r['p'][None,:])**2,axis=2)
                rho=min(np.mean(dd.min(0)<.047**2),np.mean(dd.min(1)<.047**2))
                if rho<.60:continue
                rs.append((.65*rho+.35*app,r['eid']))
            if not rs:continue
            best,eid=max(rs)
            if any(other!=eid and best-score<.07 for score,other in rs):continue
            extensions[eid].append((best,p,d,len(pixels)*16))
        # Single capture cannot create duplicate parts (nor corroborate itself).
        for eid,choices in extensions.items():
            choices.sort(key=lambda c:-c[0])
            if len(choices)>1 and choices[0][0]-choices[1][0]<.07:continue
            score,p,d,area=choices[0]
            patches.append(dict(local_id='maskseg:alternate:'+eid,entity_id=eid,points_camera=compact_support(p),
                dino=d,capture_dino=d,clip=None,quality=float(score),support_points=int(area),observation_support='current_mask_depth'))
        seeded+=len(fresh);added+=len(patches)
        # No self-propagation: only direct original source observations seed.
        history[f['source_id']]=(old+fresh)[-256:]
        out.append(dict(f,surfaces=[*surfaces,*patches]))
    return out,dict(direct_anchors=seeded,new_owner_observations=added)


def run(d):
    b,frames,_=load_inputs(d);treatment,stats=extend(frames)
    arms={}
    for mode,ff in [('baseline',frames),('part_views',treatment)]:
        arm=terminal_backend(b,ff,dict(b.config,rendezvous_registration=True,object_rgbd_certificates=True,compact_part_links=True))
        arm._optimize();arm._update_entities()
        arms[mode]=(ff,graph(arm,d.name,mode),dict(arm.inferred_memberships))
    results={}
    for mode,(ff,snap,ids) in arms.items():
        c=load_cohort(d,physical_surfaces=True,include_point_votes=True,predicted_surfaces={f['id']:f['surfaces'] for f in ff})
        results[mode]=summarize(c,snap,ids,True)
    return dict(run=d.name,**stats,results=results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);cv2.setNumThreads(1)
    print(json.dumps(run(p.parse_args().run.resolve()),indent=2))
