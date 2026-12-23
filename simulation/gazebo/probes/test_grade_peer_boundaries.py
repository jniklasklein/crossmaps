import json

import numpy as np
import pytest

from grade_peer_boundaries import apply_edits, boundary_f1, grade, injected_key, metrics, relation, summarize
import peer_boundary_replay as runner
import registered_object_support as reg


def objects():
    gt=np.zeros((18,24),int);gt[3:12,3:9]=1;gt[3:12,9:15]=2
    gt[14:,20:]=-1
    return gt,gt==1,gt==2,{1:'pot:a',2:'pot:b'}


def test_split_keeps_all_unexplained_pixels_and_only_measured_children():
    gt,x,y,names=objects();blob=x|y;blob[12:14,3:15]=True
    sides=[x.copy(),y.copy()];sides[0][3]=False
    after,c=apply_edits({'orig':blob},[({'kind':'split','target_keys':['orig']},sides,np.zeros_like(blob))])
    assert np.array_equal(blob,np.logical_or.reduce(list(after.values())))
    assert np.array_equal(after['orig'],blob&~(sides[0]|sides[1]))
    assert c['unresolved_split_sites']==30
    score=summarize(metrics(gt,after,names));assert score['iou50']==2 and score['neighbor_clean_separate']==1
    assert summarize(metrics(gt,{'orig':blob},names))['neighbor_same_best_mask']==1


def test_join_cannot_steal_another_owners_bridge_or_add_hidden_pixels():
    gt,x,y,names=objects();third=np.zeros_like(x);third[12,3]=True
    bridge=third.copy();bridge[13,3]=True
    after,c=apply_edits({'x':x,'y':y,'other':third},[({'kind':'join','target_keys':['x','y']},[x,y],bridge)])
    joined=after['boundary_derived',1]
    assert np.array_equal(after['other'],third)
    assert not joined[12,3] and joined[13,3] and c['added_visible_bridge_sites']==1
    assert (joined^((x|y))).sum()==1
    assert relation(gt,[x,y],names,'join')[1]=='wrong'


def test_unknown_does_not_create_perfect_edges_and_wrong_extra_masks_count():
    gt,x,y,names=objects()
    before=summarize(metrics(gt,{'x':x,'y':y},names))
    dup=summarize(metrics(gt,{'x':x,'y':y,'another_x':x},names))
    assert before['one_to_one_mean_boundary_f1']==before['one_to_one_mean_iou']==before['pq50']==1.
    assert dup['one_to_one_mean_iou']==1. and dup['pq50']<1.
    assert not boundary_f1(x,x,x)
    # 12 samples *on one named GT instance*, not just 12 total.
    small=np.zeros_like(x);small[3,3:9]=True
    assert relation(gt,[small,x],names,'join')[1]=='unscorable'
    assert summarize(metrics(gt,{},names))['one_to_one_mean_iou']==0.


def test_exact_injected_key_requires_both_siblings_and_the_right_operation():
    a='fault:over:3:mask:14:0';b='fault:over:3:mask:14:1'
    assert injected_key([a,b],'join')=='fault:over:3:mask:14'
    assert injected_key([a,b.replace(':3:',':4:')],'join') is None
    assert injected_key([a,b],'split') is None
    assert injected_key(['mask:1'],'split') is None


def test_end_to_end_denominator_fault_count_and_tamper(tmp_path):
    pred,clip=tmp_path/'pred',tmp_path/'clip';targets=['rover_a/10.npz','rover_a/20.npz']
    (pred/'targets/rover_a').mkdir(parents=True);(pred/'masks').mkdir()
    (clip/'evaluation/rover_a').mkdir(parents=True);gt,x,y,n=objects()
    blob=x|y;key='fault:under:0:mask:3+mask:7';ss={}
    for t in targets:
        np.savez(clip/'evaluation'/t,labels=gt)
        p=pred/'targets'/t;np.savez(p,bits=np.packbits([blob],axis=-1),width=gt.shape[1],keys=[key]);ss[t]=reg.digest(p)
    manifest=dict(evaluation=dict(instances=n),robots={'rover_a':[dict(path=t) for t in targets]})
    reg.save(clip/'manifest.json',manifest);bridge=np.zeros_like(x);sig=runner.mask_digest((blob,x,y,bridge))
    ev=pred/'masks'/(sig+'.npz');np.savez(ev,before=[blob],sides=[x,y],bridge=bridge)
    row=dict(target=targets[0],peer='rover_b/9.npz',reference='rover_b/9.npz',pair='p',kind='split',target_keys=[key],
             state='confirmed',later=[[targets[1],'confirmed']],evidence_sha256=sig)
    receipt=dict(basis='masks',reference='peer',challenge='under',manifest_sha256=reg.digest(clip/'manifest.json'),
        applied=[row],hypotheses=[row],target_files=ss,mask_files={sig:reg.digest(ev)},targets=targets)
    reg.save(pred/'prediction.json',receipt)
    result=grade(clip,pred,tmp_path/'results.json')
    assert result['counts']['evaluated_targets']==2 and result['counts']['unchanged_targets']==1
    assert result['counts']['injected_faults']==2 and result['counts']['exact_injected_edits_correct']==1
    assert result['metrics']['after']['eligible_instances']==4
    with ev.open('ab') as fd:fd.write(b'changed')
    with pytest.raises(ValueError,match='Modified proposal'):grade(clip,pred,tmp_path/'other.json')
