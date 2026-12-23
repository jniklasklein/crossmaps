import numpy as np

from grade_boundary_opportunities import camera_map,cases,partitions


def bank(gt,masks):return (masks,*partitions(masks,gt))


def test_undersplit_requires_two_independently_visible_clean_peer_instances():
    gt=np.zeros((12,18),int);gt[2:8,1:7]=1;gt[2:8,8:14]=2
    a,b=gt==1,gt==2;target=bank(gt,{'receiver':a|b})
    peer=bank(gt,{'s0':a,'s0dup':a.copy(),'s1':b})
    split=[v for v in cases(target,peer) if v[0]=='split']
    assert len(split)==1
    kind,logical_tags,possible,choices=split[0]
    assert logical_tags==(1,2) and possible and len(choices)==2  # one GT pair, two arbitrary duplicates
    peer=bank(gt,{'mixed':a|b})
    assert not [v for v in cases(target,peer) if v[0]=='split'][0][3]


def test_fragmented_receiver_needs_two_disjoint_well_observed_fragments():
    gt=np.zeros((12,15),int);gt[1:9,1:13]=1
    first=gt==1;first[:,6:]=False
    second=gt==1;second[:,:6]=False
    peer=bank(gt,{'whole':gt==1})
    t=bank(gt,{'a':first,'a2':first.copy(),'sibling':second})
    [(kind,tags,yes,choices)]=list(cases(t,peer))
    assert (kind,tags,yes)==('join',(1,),True) and len(choices)==2
    assert all(a!=b for (a,b),_,_ in choices)
    [(kind,tags,yes,_)]=list(cases(bank(gt,{'a':first,'copy':first}),peer))
    assert not yes


def test_background_and_unknown_do_not_create_pure_evidence_from_a_sliver():
    gt=np.zeros((16,16),int);gt[:4,:4]=1
    _,clean,mixed=partitions({'entire':np.ones_like(gt,bool)},gt)
    assert not clean and not mixed
    gt[gt==0]=-1
    _,clean,_=partitions({'mostly unknown':np.ones_like(gt,bool)},gt)
    assert not clean


def test_estimated_reprojection_counts_unique_measured_depth_consistent_sites():
    k=np.diag([10.,10.,1.]);z=np.full((6,7),2.);dst=z.copy()
    dst[2,3]=1.;dst[1,2]=3.;dst[0,0]=0
    i,j=camera_map((z,k),(dst,k),np.eye(4))
    assert len(j)==z.size-3 and len(np.unique(j))==len(j) and np.array_equal(i,j)
    T=np.eye(4);T[2,3]=.25
    assert len(camera_map((z,k),(dst,k),T)[1])==0
