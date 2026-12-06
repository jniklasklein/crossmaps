from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).parent/'probes'))
from score_steady_segments import match
from replay_steady_masks import mask_comparison


def frame():
    return dict(t=10**9,r='rover_a',s='session1',T=np.eye(4),
                K=np.array([[250,0,50],[0,250,50],[0,0,1]]),
                p=np.array([[0.,0.,1.],[.2,0.,1.]]),ids=np.array([20,30]),
                color=np.zeros((2,3),np.uint8))


def test_correspondence_independent_of_label_and_record_order():
    prior,cur=frame(),frame()
    cur.update(t=2*10**9,ids=np.array([7,8]),p=cur['p'][::-1].copy())
    result=match(prior,cur)
    assert result['compared']==result['changed']==2
    cur['ids']=np.array([30,20])
    assert match(prior,cur)['changed']==0
    cur['p'][0,2]+=.08
    cur['color'][1]=255
    assert match(prior,cur)['compared']==0


def test_different_capture_trajectory_calibration_and_session_rejected():
    a,b=frame(),frame()
    assert match(a,b) is None
    b['t']=3*10**9;b['s']='session2'
    assert match(a,b) is None
    b['s']=a['s'];b['K'][0,0]=310
    assert match(a,b) is None
    b['K']=a['K'];b['T'][0,3]=.03
    assert match(a,b) is None


def test_mask_grader_not_fooled_by_proposal_reordering_or_a_split():
    shape=(80,80)
    f=(np.zeros((*shape,3),np.uint8),np.ones(shape,np.float32),np.eye(4),frame()['K'])
    left=np.indices(shape)[1]<40;right=~left
    assert mask_comparison(f,f,[left,right],[right,left])['mutual_iou75']==2
    parts=[left&(np.indices(shape)[0]<40),left&(np.indices(shape)[0]>=40),right]
    assert mask_comparison(f,f,[left,right],parts)['mutual_iou75']==1
