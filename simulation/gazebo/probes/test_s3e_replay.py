import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import s3e_replay as e9


def view(i, robot, x, epoch=0):
    pose = np.eye(4)
    pose[0,3] = x
    # Matched plane translated 20 pixels between the two cameras.
    textured = np.random.default_rng(42).integers(0,256,(240,340,3),dtype=np.uint8)
    offset = int(round(100*x)) if x < .3 else 0
    return dict(id=str(i), robot_id=robot, epoch=epoch, stamp_ns=i+1,
                arrival_s=float(i), T_local_camera=pose, K=np.array([[200.,0,160],[0,200.,120],[0,0,1.]]),
                rgb=textured[:,offset:offset+320].copy(), depth=np.full((240,320),2.,np.float32),
                session_id=str(epoch), source_id=robot+str(epoch), feature_space_id='test',
                global_descriptor=np.ones(384, np.float32), surfaces=[])


class TestReplay(unittest.TestCase):
    def test_never_mix_epochs_or_robots(self):
        frames = [view(0,'rover_a',0),view(1,'rover_b',0),view(2,'rover_a',0,1),
                  view(3,'rover_a',.2,1)]
        self.assertEqual(list(e9.adjacent(frames)),[(3,2)])
        subset, stats = e9.survey(frames)
        self.assertEqual([f['id'] for f in subset],['1','2','3'])
        self.assertEqual(stats['rover_a']['excluded'],{'other_epoch':1})
        self.assertEqual(e9.sparse.clusters(subset),[0,1,1])

    def test_discard_nontransitive_without_changing_radius(self):
        frames = [view(i,'rover_a',x) for i,x in enumerate((0,.2,4,4.2,8.5,7.99))]
        subset, stats = e9.survey(frames)
        self.assertEqual([f['id'] for f in subset],['0','1','3','4'])
        self.assertEqual(stats['rover_a']['excluded'],{'nontransitive':2})
        self.assertEqual(e9.sparse.clusters(subset),[0,0,2,3])

    def test_no_depth_keeps_failed_checks_but_no_links(self):
        frames = [view(i,r,0) for i,r in enumerate(e9.FLEET[:3])]
        for f in frames:
            f['depth'][:] = 0.
        arms = e9.replay(frames, workers=1)['results']
        for results in arms.values():
            self.assertEqual(results['checks'],3)
            self.assertEqual(results['verified'],0)
            self.assertFalse(any(results['picks'].values()))
            self.assertFalse(any(results['requests'].values()))

    def test_suppressed_epoch_can_only_affect_fit_diagnostic(self):
        frames = [view(0,'rover_a',0), view(1,'rover_b',0),view(2,'rover_a',0,1)]
        report = e9.replay(frames, workers=1)
        self.assertEqual(report['order'], ['0','1'])
        self.assertEqual(report['results']['full']['order'], [[1,0]])
        self.assertEqual(report['local_pairs'], [])
        extra = report['all_observations']
        self.assertEqual(extra['verified'],2)
        self.assertEqual([x['pair'] for x in extra['pairs']],[['1','0'],['2','1']])

    def test_loader_checks_capture_digest_and_clock_order(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            for path in ('captures','features'):
                (folder/path).mkdir()
            for i,robot in enumerate(('rover_b','rover_a')):
                v = view(i,robot,0)
                data = {k:v[k] for k in ('K','depth','T_local_camera','rgb','epoch','stamp_ns')}
                name = str(1-i)+'.npz'
                capture = folder/'captures'/name
                np.savez(capture,robot=robot,block=0,**data)
                meta = dict(id=capture.stem,robot_id=robot, input_sha256=e9.ev.sha(capture),
                            feature_space_id='test',surfaces=[])
                np.savez(folder/'features'/name,metadata=json.dumps(meta),global_descriptor=v['global_descriptor'])
            self.assertEqual([f['id'] for f in e9.load(folder)],['1','0'])
            np.savez(capture,robot=robot,block=0,unexpected=True,**data)
            with self.assertRaisesRegex(ValueError,'capture'):
                e9.load(folder)

    def test_frozen_two_fit_gate_and_missing_rival_abstention(self):
        frames = [view(0,'rover_a',0), view(1,'rover_a',.2), view(2,'rover_b',0),view(3,'rover_b',.2)]
        report = e9.replay(frames, workers=1)
        full,cold = (report['results'][k] for k in ('full','cold'))
        self.assertEqual(full['checks'],4)
        self.assertEqual(cold['checks'],2)
        self.assertEqual(len(full['picks']['direct']),1)
        self.assertEqual(cold['picks']['direct'],[])
        self.assertEqual(full['picks']['reuse'],[])
        self.assertEqual(full['picks']['active_any'],[])
        json.dumps(report, allow_nan=False)

    def test_constants_unchanged(self):
        self.assertIn('simulation/gazebo/probes/terminal_active_replay.py', e9.policy())
        self.assertEqual(e9.ev.VERIFY,dict(min_inliers=12,min_overlap=.25,max_rmse=.065,matcher_mode='auto'))

    def test_depth_audit_attributes_missing_distant_and_edge_separately(self):
        f = view(1,'rover_b',0.)
        f['depth'][:, :15] = 0.
        f['depth'][:, 15:25] = 9.
        f['depth'][:, 31] = 3.
        mask = e9._depth_masks(f, np.array([[10,10],[20,10],[30,10],[40,10]]))
        self.assertEqual([x.astype(int).tolist() for x in mask],
                         [[0,1,1,1],[0,0,1,1],[0,0,0,1]])

    def test_cold_request_must_use_distinct_peer_image(self):
        rival = view(0,'rover_a',9.)
        rival['global_descriptor'] *= -1
        rival['rgb'][:] = 0
        frames = [rival, view(1,'rover_a',0),view(2,'rover_a',.2),
                  view(3,'rover_b',0),view(4,'rover_b',.2)]
        arms = e9.replay(frames,workers=1)['results']
        self.assertEqual(len(arms['full']['picks']['reuse']),1)
        cold = arms['cold']
        self.assertEqual(cold['picks']['reuse'],[])
        for policy in ('passive','active'):
            self.assertEqual(cold['costs'][policy]['fetches'],1)
            self.assertEqual(len(cold['picks'][policy+'_any']),1)
            seed,pair = cold['requests'][policy][0]
            self.assertNotEqual(seed[1],pair[1])

    def test_on_demand_replay_matches_exhaustive_e8_decisions(self):
        rival = view(0,'rover_b',9.)
        rival['global_descriptor'] *= -1
        rival['rgb'][:] = 0
        frames = [rival, view(1,'rover_a',0),view(2,'rover_a',0),view(3,'rover_a',.2),
                  view(4,'rover_b',0),view(5,'rover_b',.2)]
        # A visually similar but depthless observation occupies the second
        # slot. The third view must be read only if a policy requests it.
        frames[2]['depth'][:] = 0.
        frames[3]['global_descriptor'][0] = 0.
        trial = e9.replay(frames,workers=1)['results']
        self.assertTrue(trial['full']['requests']['active'])
        pairs = [(q,t) for q,f in enumerate(frames) for t in range(q)
                 if frames[t]['robot_id'] != f['robot_id']]
        with e9.ev.worker_settings(len(frames)):
            grid = e9.verify(frames, pairs, 1)
            records,_,_ = e9.certificates(frames, grid)
            archive = {(frames[q]['id'],frames[t]['id']):v for (q,t),v in grid.items()}
            order = {tuple(p):n for n,p in enumerate(trial['full']['order'])}
            dino = e9.e8.similarity([f['global_descriptor'] for f in frames])
            sizes = {i:len(e9.e8._encode_evidence(f)) for i,f in enumerate(frames)}
            edges, rows = e9.e8.blind(frames, records, [dict(image=order)], archive, dino,
                                     e9.e8.material_score(frames,dino), sizes, e9.e8.Witness(frames))
        for (_,_,mode),(choices,costs) in rows.items():
            for arm, winners in choices.items():
                self.assertEqual(trial[mode]['picks'][arm],
                                 [list(edges[i].frames) for i in sorted(winners.values())])
                if any(costs[arm]):
                    self.assertEqual(trial[mode]['costs'][arm],dict(zip(e9.e8.FIELDS[2:],costs[arm])))


if __name__ == '__main__':
    unittest.main()
