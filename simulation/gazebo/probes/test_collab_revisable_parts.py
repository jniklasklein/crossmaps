import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'crossmaps_dino_experimental'))
from collab_revisable_parts import RevisableParts, _ray_support, _score


def obs(s,t,d=0,objects=(0,),code=-2,names=('source:7',),base_code=None,profiles=None):
    pose=np.eye(4);pose[0,3]=d/80
    z=np.full((64,96),3.,np.float32);rgb=np.full((*z.shape,3),120,np.uint8)
    m=[];raw=np.zeros(z.shape,np.int32);base=raw.copy()
    for i,dx in enumerate(objects):
        x=45+dx-d; mask=np.zeros(z.shape,bool);mask[22:35,x:x+12]=True
        z[mask]=1.;rgb[mask]=[70,100,150];raw[mask]=code
        base[mask]=code if base_code is None else base_code
        m.append(mask)
    if profiles:profiles(raw,base,z,m,rgb)
    before=raw.copy(),base.copy()
    out,ids=s.observe(stamp=int(t*1e9),depth=z,K=np.array([[80.,0,48],[0,80,32],[0,0,1.]]),
        pose=pose,bgr=rgb,owners=raw,local_ids=names,masks=m,step=1,calibration='c',
        base_owners=base,base_ids=names)
    assert np.array_equal(before[0],raw) and np.array_equal(before[1],base)
    assert np.array_equal(out[base>0],base[base>0])
    return out,ids,m


def test_tentative_membership_confirmed_from_distinct_views_not_stationary_repetition():
    s=RevisableParts()
    obs(s,1);out,_,_=obs(s,2)
    assert out.max()==0 and s.snapshot()['nodes'][0]['state']=='tentative'
    out,ids,m=obs(s,3,6)
    assert ids==('source:7',) and set(out[m[0]])=={1}
    n,=s.snapshot()['nodes']
    assert n['object_id']=='source:7' and n['state']=='confirmed' and len(n['observations'])==2
    # A missing mask cannot paint or re-vote its previous extent.
    out,_,_=obs(s,4,6,objects=());assert out.max()==0
    assert s.snapshot()['nodes'][0]['observed_now'] is False


def test_same_tentative_part_is_split_only_on_distinct_observed_bodies():
    s=RevisableParts()
    obs(s,1,objects=(-13,3))
    out,names,m=obs(s,2,6,objects=(-13,3))
    a,b=[{names[j-1] for j in out[p] if j>0} for p in m]
    assert len(a)==len(b)==1 and a.isdisjoint(b) and 'source:7' not in a|b
    assert all(n['separate_from'] for n in s.snapshot()['nodes'])
    assert all(e['reason']=='split_separated_parts' for e in s.snapshot()['events'])


def test_an_independent_positive_anchor_is_rendered_into_a_blank_reobservation():
    s=RevisableParts();obs(s,1,code=1)
    out,names,ms=obs(s,2,6,code=-1)
    assert names==('source:7',) and set(out[ms[0]])=={1}
    # Occupied native/frozen-C site may not change, even atop our part.
    def other(raw,base,z,m,rgb):
        y,x=np.nonzero(m[0]);raw[y[:3],x[:3]]=2;base[y[:3],x[:3]]=2
    out,_,ms=obs(s,3,9,code=-1,names=('source:7','second'),profiles=other)
    assert (out[ms[0]]==2).sum()==3


def test_conflicting_positive_source_names_withdraw_without_rewriting_measurements():
    s=RevisableParts()
    obs(s,1,code=1,names=('old','other'));obs(s,2,6,code=1,names=('old','other'))
    out,_,ms=obs(s,3,11,code=2,names=('old','other'))
    assert set(out[ms[0]])=={2}
    n,=s.snapshot()['nodes'];assert n['state']=='withdrawn' and n['object_id'] is None
    assert s.snapshot()['events'][-1]['reason']=='competing_positive_measurements'


def test_visibility_denominator_does_not_count_an_occluder_as_agreement_or_contradiction():
    z=np.array([[1.,.55,3.,0]],np.float32)
    k=np.eye(3);pose=np.eye(4)
    v=SimpleNamespace(x=0,y=0,depth=np.array([[1.,0.,0.,0.]]),k=k,pose=pose)
    points=np.array([[0.,0.,1.],[1.,0.,1.],[2.,0.,1.],[3.,0.,1.]])
    assert _ray_support(points,SimpleNamespace(depth=z,origin=(0,0),view=v))==(1,2,4)


def test_free_space_withdrawal_and_reset_do_not_recycle_source_keys():
    s=RevisableParts();obs(s,1);obs(s,2,6)
    key=s.snapshot()['nodes'][0]['fragment_id']
    def occ(raw,base,z,m,rgb):z[:]=.5
    for t in (3,4):obs(s,t,6,objects=(),profiles=occ)
    assert len(s.snapshot()['nodes'])==1
    for t in (5,6):obs(s,t,6,objects=())
    assert not s.snapshot()['nodes'] and s.snapshot()['events'][-1]['reason']=='free_space'
    s.reset_continuity();obs(s,1);assert s.snapshot()['nodes'][0]['fragment_id']>key


def test_current_positive_elsewhere_reserves_its_name_even_after_membership_confirmed():
    s=RevisableParts();obs(s,1);out,_,_=obs(s,2,6);assert out.max()>0
    def reserved(raw,base,z,m,rgb):
        # A few confident sites agree; most of this same real positive owner
        # is confidently measured on an incompatible object elsewhere today.
        y,x=np.nonzero(m[0]);raw[y[:3],x[:3]]=1;base[y[:3],x[:3]]=1
        raw[5:8,5:14]=1;base[5:8,5:14]=1
    out,_,ms=obs(s,3,11,profiles=reserved)
    assert (out[ms[0]]>0).sum()==3
    assert s.snapshot()['nodes'][0]['state']=='withdrawn'
    assert s.snapshot()['events'][-1]['reason']=='current_surface_reserved'


def test_split_source_with_positive_part_elsewhere_is_not_relabelled_from_visible_gap_alone():
    s=RevisableParts()
    def semantically_unresolved(raw,base,z,m,rgb):
        raw[20:35,70:75]=1;base[20:35,70:75]=1
    for t,d in [(1,0),(2,6),(3,12)]:
        out,_,ms=obs(s,t,d,objects=(-13,3),profiles=semantically_unresolved)
    assert all(not (out[m]>0).any() for m in ms)
    assert not any(n['state']=='confirmed' for n in s.snapshot()['nodes'])


def test_visibility_explains_occlusions_but_never_turns_a_tiny_patch_into_confirmation():
    pose=np.eye(4);k=np.eye(3);pts=np.array([[float(i),0.,1.] for i in range(100)])
    def shot(size):
        depth=np.full((1,100),.5);depth[:,:size]=1.
        mask_depth=np.zeros((1,100));mask_depth[:,:size]=1.
        v=SimpleNamespace(span=.15,center=np.zeros(3),color=np.array([1.]),k=k,pose=pose,points=pts,
                          x=0,y=0,depth=mask_depth)
        return SimpleNamespace(view=v,depth=depth,origin=(0,0))
    # Both sides have perfect agreement on the testable rays, but evidence is
    # insufficient when the common visible patch covers only 9% of each view.
    assert _score(shot(9),shot(9))==0
    assert _score(shot(55),shot(55))>0
    bad=shot(55);bad.depth[:,55:]=3. # seeing through the old surface is NOT occlusion
    assert _score(shot(55),bad)==0


def test_snapshots_are_isolated_and_reference_bank_never_accumulates_stationary_votes():
    s=RevisableParts()
    for i,d in enumerate((0,6,9,12,16,16,16)):
        obs(s,i+1,d)
    snap=s.snapshot();node,=snap['nodes']
    assert len(node['observations'])<=3
    assert node['observations'][0]==dict(stamp_ns=int(1e9),source_owner=None,tentative_owner='source:7')
    assert all(v['stamp_ns']<6e9 for v in node['observations'])
    node['observations'].clear();snap['events'][0]['object_id']='bad'
    assert s.snapshot()['nodes'][0]['observations'] and s.snapshot()['events'][0]['object_id']=='source:7'


def test_fragment_capacity_is_hard_bounded_and_eviction_cannot_reuse_ids(monkeypatch):
    import collab_revisable_parts as parts
    # Isolate capacity from measurement scoring: one unseen fragment per
    # capture, with nothing providing evidence-of-absence against older ones.
    monkeypatch.setattr(parts,'_score',lambda *_:0.)
    monkeypatch.setattr(parts,'_free_space',lambda *_:False)
    s=RevisableParts()
    for i in range(75):obs(s,i+1)
    assert len(s.snapshot()['nodes'])==64
    obs(s,200)
    final=s.snapshot()
    assert len(final['nodes'])==1 and final['nodes'][0]['fragment_id']>64
    assert len(final['events'])<=32
