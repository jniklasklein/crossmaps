"""Only pairs in the same two coordinate blocks can potentially corroborate."""
import unittest

import numpy as np

from annex_negative import audit, libraries


def observation(key, block, offset, seed):
    robot = 'rover_'+key[0]
    pose = np.eye(4)
    pose[0,3] = offset
    return dict(id=key,robot_id=robot,source_id=robot+':annex',session_id=robot+'-session',
                block=block,T_local_camera=pose,stamp_ns=seed*10**9,K=np.eye(3),
                depth=np.ones((48,64),np.float32),
                rgb=np.random.default_rng(seed).integers(256,size=(48,64,3),dtype=np.uint8))


def examples():
    frames = [observation('a1',0,0.,1),observation('a2',0,.20,2),
              observation('b1',1,0.,3),observation('b2',1,0.,4)]
    data = {x['id']:x for x in frames}
    jobs = [('a1','b1'),('a2','b2')]
    grid = {(q,t):dict(ok=True,reason='test_fit',translation_sigma=.1,rotation_sigma=.1,
                       T_target_source=data[q]['T_local_camera']) for q,t in jobs}
    return jobs,data,grid


class NegativeControl(unittest.TestCase):
    def test_native_active_pair_only_if_same_gauge(self):
        jobs,data,grid = examples()
        report = audit(jobs,data,grid)
        self.assertEqual(report['false_fits'],2)
        self.assertEqual(report['promoted_blocks'],1)
        self.assertEqual(report['isolated_promotions'],1)
        for key in ('a2','b2'):
            own = dict(data)
            own[key] = dict(data[key],block=7)
            report = audit(jobs,own,grid)
            self.assertEqual(report['false_fits'],2)
            self.assertEqual(report['promoted_blocks'],0)
            self.assertEqual(report['isolated_two_fit_tests'],0)

    def test_rejected_check_and_conflicts(self):
        jobs,data,grid = examples()
        grid[jobs[1]]['T_target_source'] = np.eye(4)
        report = audit(jobs,data,grid)
        self.assertEqual(report['isolated_two_fit_tests'],1)
        self.assertEqual(report['promoted_blocks'],0)
        grid[jobs[1]] = dict(ok=False,reason='rejected')
        report = audit(jobs,data,grid)
        self.assertEqual(report['false_fits'],1)
        self.assertEqual(report['isolated_two_fit_tests'],0)
        self.assertEqual(report['promoted_blocks'],0)

    def test_true_room_removed(self):
        peers = [dict(id=str(n)) for n in range(17)]
        labels = {str(n):dict(room=n,kind='reference' if not n else 'similar' if n%2 else 'varied')
                  for n in range(17)}
        sets = {k:{f['id'] for f in bank} for k,bank in libraries(peers,labels)}
        self.assertEqual(set(sets),{'similar_8','varied_8','combined'})
        self.assertEqual(sets['combined'],set(labels)-{'0'})
        self.assertFalse(sets['similar_8'] & sets['varied_8'])
        self.assertEqual(sets['similar_8'] | sets['varied_8'],sets['combined'])
