"""Independent, simulation-only judge of what a *rendered* canonical ID paints.

Never use sparse endpoint classifications to name a shared group. Every full
capture contributes raw known/void pixels. On each rover independently, name
the first half of eligible captures and check that name again in the later
half. This is a temporal consistency check of the frozen graph, NOT a mapping
training holdout or a new acceptance decision.
"""
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np


BACKGROUND='<structure>'
POLICY=dict(min_known_per_capture=24,min_known_fraction=.5,min_majority=.7,
            min_temporal_span_s=1.,max_captures=256)


def _top(c):
    return min(c,key=lambda n:(-c[n],n)) if c else None


def _summary(c):
    k=_top(c);s=sum(c.values())
    return dict(top=k,known=s,purity=round(c[k]/s,4) if k else None)


def _half(rows):
    votes=sum((r[2] for r in rows),Counter());c=_summary(votes);top=c['top'];req=POLICY['min_majority']
    agree=sum(_top(v)==top and v[top]>=req*sum(v.values()) for _,_,v,_ in rows) if top else 0
    return dict(**c,captures=len(rows),agreeing_captures=agree,
                name=top if top and votes[top]>=req*c['known'] and agree>=req*len(rows) else None)


class CameraIdAudit:
    def __init__(self,visible,*,pair_ids=()):
        self.visible=set(visible);self.pair_ids=set(pair_ids);self.pair={}
        self.groups=defaultdict(lambda:defaultdict(list));self.frames=set();self.sources=set()

    def add(self,fid,frame,raster,table,labels,instances):
        """Source/labels already correspond to the exact grid from camera_judge_grid."""
        from collab_shared_projection import _label_styles
        if raster.evidence_kind!='capture_owners_v1':return
        if fid in self.frames:raise ValueError('Duplicate camera observation')
        self.frames.add(fid)
        robot=frame['robot_id'];self.sources.add(robot)
        _,idx,_,styles=_label_styles(raster,table);sample=idx[::4,::4]
        if sample.shape!=labels.shape:raise ValueError('Camera-id audit grid mismatch')
        keymap=sorted({s[2] for s in styles if s and s[2]})
        codes={g:i for i,g in enumerate(keymap,1)}
        pred=np.asarray([codes[s[2]] if s and s[2] else 0 for s in styles],np.int32)[sample]
        vocab={**instances,0:BACKGROUND}
        capture={}
        for i,g in enumerate(keymap,1):
            pix=labels[pred==i]
            if not pix.size:continue
            keys,counts=np.unique(pix,return_counts=True)
            known=Counter({vocab[int(k)]:int(cnt) for k,cnt in zip(keys,counts) if k>=0})
            void=int((pix<0).sum())
            self.groups[g][robot].append((int(frame.get('rgb_stamp_ns') or frame['stamp_ns']),fid,known,void))
            if fid in self.pair_ids:
                capture[g]=dict(**_summary(known),votes=dict(known.most_common()),void=void,
                                truth_visible={n:int((labels==k).sum()) for k,n in vocab.items() if n in known})
        if fid in self.pair_ids:self.pair[robot]=dict(frame=fid,ids=capture)

    def report(self,expected_frames,*,compact=False):
        if not self.frames:return dict(status='unavailable_no_exact_ownership',captures=0,total_captures=expected_frames)
        role=lambda n:'floor' if n.startswith('architecture/floor/') else 'wall' if n.startswith('architecture/wall/') else 'furnishing'
        earned=defaultdict(set);pooled=defaultdict(set);outcomes=Counter();details={}
        for g,robots in sorted(self.groups.items()):
            local={};names=[];pooled_names=[]
            for robot in sorted(self.sources):
                rows=sorted(robots.get(robot,[]));allv=sum((r[2] for r in rows),Counter())
                eligible=[r for r in rows if sum(r[2].values())>=POLICY['min_known_per_capture'] and
                          sum(r[2].values())>=POLICY['min_known_fraction']*(sum(r[2].values())+r[3])]
                mid=len(eligible)//2;earlier=_half(eligible[:mid]);later=_half(eligible[mid:])
                span=(eligible[-1][0]-eligible[0][0])/1e9 if eligible else 0.
                name=earlier['name'] if (earlier['name'] is not None and earlier['name']==later['name'] and span>=POLICY['min_temporal_span_s']) else None
                winner=_top(allv)
                pooled_names.append(winner if (len(eligible)>=2 and span>=POLICY['min_temporal_span_s'] and winner and
                    allv[winner]>=POLICY['min_majority']*sum(allv.values())) else None)
                names.append(name);local[robot]=dict(name=name,captures=len(rows),eligible=len(eligible),span_s=round(span,3),
                    earlier=earlier,later=later,all_measured=dict(**_summary(allv),votes=dict(allv.most_common()),void=sum(r[3] for r in rows)))
            pooled_name=pooled_names[0] if len(pooled_names)==2 and pooled_names[0]==pooled_names[1] else None
            if pooled_name and pooled_name!=BACKGROUND:pooled[pooled_name].add(g)
            if len(names)!=2 or any(n is None for n in names):outcome='ambiguous_or_insufficient'
            elif names[0]!=names[1]:outcome='wrong_bilateral'
            elif names[0]==BACKGROUND:outcome='unnamed_structure'
            else:
                earned[names[0]].add(g);outcome='same_named_instance'
            outcomes[outcome]+=1;details[g]=dict(outcome=outcome,pooled_bilateral_name=pooled_name,sources=local)
        answer=dict(status='scored',captures=len(self.frames),total_captures=expected_frames,
            policy=POLICY,meaning='Independent exact camera-pixel agreement, validated across earlier/later observations on each rover; not a graph decision or mapping holdout.',
            jointly_visible={r:sum(role(n)==r for n in self.visible) for r in ('furnishing','wall','floor')},
            recovered={r:sum(role(n)==r for n in earned if n in self.visible) for r in ('furnishing','wall','floor')},
            recovered_names=sorted(self.visible.intersection(earned)),group_outcomes=dict(outcomes),
            pooled_recovered={r:sum(role(n)==r for n in pooled if n in self.visible) for r in ('furnishing','wall','floor')},
            pooled_only_names=sorted(self.visible.intersection(pooled)-earned.keys()),
            wrong_bilateral=outcomes['wrong_bilateral'],ambiguous_or_insufficient=outcomes['ambiguous_or_insufficient'],
            canonical_ids={n:sorted(gs) for n,gs in earned.items() if n in self.visible})
        if not compact:answer.update(group_audit=details,raw_pair_votes=self.pair)
        return answer


def score_frozen_camera_ids(run_dir,frozen,jointly_visible_names,*,pair_ids=(),compact=True):
    """Bounded terminal-only convenience entry point. An existing judge may
    instead feed CameraIdAudit directly to avoid re-rendering any truth image."""
    from zipfile import ZipFile
    from collab_camera_archive import FIELD,decode
    from object_truth import ObjectTruth
    from score_recorded_shared_ids import APP,camera_judge_grid,original_camera,raster_table,terminal_snapshot
    d=Path(run_dir);snap=terminal_snapshot(d,frozen);frames=frozen['frames'];size=len(frames)
    if size>POLICY['max_captures']:return dict(status='unavailable_capture_bound',captures=0,total_captures=size)
    membership={m['id']:g['id'] for g in snap['global_entities'] for m in g['members']}
    effective={}
    for e in snap['entity_links']:
        if not (e.get('state')=='accepted' and all(e.get(k) is True for k in ('active','alignment_valid','compatible_current'))):continue
        a,b=e['members'];g=membership.get(a)
        if g and membership.get(b)==g:effective.update({a:g,b:g})
    folder=APP/'.runtime'/'collaboration'/('benchmark-'+d.name)/'evidence';judge=None
    audit=CameraIdAudit(jointly_visible_names,pair_ids=pair_ids)
    for fid,row in sorted(frames.items()):
        with ZipFile(folder/('frame-'+fid+'.npz')) as z:
            if FIELD+'.npy' not in z.namelist():continue
        f=original_camera(d,frames,fid);r=decode(f,0.)
        if r is None:continue
        if judge is None:judge=ObjectTruth.from_sdf(d/'world'/'crossmaps_lab.sdf',physical_surfaces=True)
        labels,_=camera_judge_grid(f,r,judge,row['T_world_camera'])
        audit.add(fid,f,r,raster_table(f,r,effective),labels,judge.instances)
    return audit.report(size,compact=compact)
