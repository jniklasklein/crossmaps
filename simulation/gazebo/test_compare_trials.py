import copy
import json
from pathlib import Path
import tempfile
import unittest

from compare_trials import compare,show


def fixture(run_id, clean=True):
    return dict(schema=1,run_id=run_id,status='ready',coverage=dict(associated=4,keyframes=4),
                benchmark=dict(schema=1,scenario_id='twins',run_id=run_id,status='completed',
                    complete_telemetry=True,protocol_clean=clean,
                    experiment=dict(appearance='distinct',retrieval_mode='multicue',noise_seed=42,
                                    protocol_hash='route1',code_hash='code1'),
                    planned_phases=[dict(id='private',kind='alias_negative'),dict(id='meet',kind='rendezvous')],
                    windows=[dict(id='private',kind='alias_negative',status='closed',
                            first_wall_s=dict(proposed=.2, verified=None),counts=dict(wrong_auto_accepted=1),
                            retained_captures=dict(rover_a=2,rover_b=3))],
                    overall=dict(counts=dict(unscored_auto_accepted=0,wrong_auto_accepted=1))))


class CompareTests(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root=Path(t.name)

    def save(self,name,obj):
        path=self.root/name/'evidence'/'evaluation.json'
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(obj))
        return path

    def test_incomplete_and_unreached_kept_separate_from_zero(self):
        f=fixture('test')
        f['benchmark'].update(status='failed',complete_telemetry=False,reason='motion timeout')
        f['coverage']['associated']=1
        f['benchmark']['overall']['counts']['unscored_auto_accepted']=2
        p=self.save('test',f)
        result=compare([p.parent.parent, self.root/'missing'])
        row,missing=result['trials']
        self.assertEqual(row['status'],'failed')
        self.assertEqual(missing['status'],'unreadable')
        self.assertEqual(row['windows'][0]['wrong_auto_accepted'],1)
        self.assertEqual(row['windows'][1]['status'],'not_reached')
        self.assertIsNone(row['windows'][1]['first_wall_s']['verified'])
        self.assertIsNone(row['windows'][1]['wrong_auto_accepted'])
        self.assertIn('Ground-truth association incomplete',' '.join(row['warnings']))
        self.assertIn('Incomplete event telemetry',' '.join(row['warnings']))
        self.assertIn('meet [rendezvous, not_reached]',show(result))

    def test_protocol_hash_code_seed_and_treatment_checks(self):
        f=fixture('a');g=fixture('b')
        g['benchmark']['experiment']['retrieval_mode']='geometry'
        a=self.save('a',f);b=self.save('b',g)
        self.assertFalse(compare([a,b])['pair_warnings'])
        g=copy.deepcopy(g);g['run_id']=g['benchmark']['run_id']='c'
        g['benchmark']['experiment'].update(appearance='identical',protocol_hash='route2',code_hash='code2')
        c=self.save('c',g)
        reasons=compare([a,c])['pair_warnings'][0]['reasons']
        self.assertEqual(len(reasons),3)
        self.assertIn('duplicate',show(compare([a,a])))

    def test_guard_invalid_sources_and_contamination(self):
        p=self.save('manual',fixture('manual',False))
        self.assertIn('Operator intervention',show(compare([p])))
        bad=self.root/'bad.json';bad.write_bytes(b' '*(1024**2+1))
        alias=self.root/'alias.json';alias.symlink_to(p)
        for path in (bad,alias,self.save('legacy',{'schema':1})):
            self.assertEqual(compare([path])['trials'][0]['status'],'unreadable')

    def test_witness_and_perspective_are_separate_treatments(self):
        a,b=fixture('before'),fixture('after')
        b['benchmark']['experiment'].update(perspective_checks=True,witness_search=True)
        report=compare([self.save('before',a),self.save('after',b)])
        self.assertIn('perspective_checks, witness_search vary',show(report))
        self.assertFalse(report['trials'][0]['perspective_checks'])

    def test_entity_view_diversity_is_a_distinct_pairing_factor(self):
        a,b=fixture('before'),fixture('after')
        b['benchmark']['experiment'].update(entity_view_diversity=True,witness_search=True)
        report=compare([self.save('before',a),self.save('after',b)])
        self.assertIn('witness_search, entity_view_diversity vary',show(report))
        self.assertFalse(report['trials'][0]['entity_view_diversity'])  # historical arm
        self.assertIn('entity view diversity True',show(report))

    def test_maze_pose_ab_is_one_treatment_and_displays_turn_errors(self):
        f=fixture('wheel'); f['benchmark']['scenario_id']='rendezvous_maze_v1'
        f['benchmark']['planned_phases'][0]['kind']=f['benchmark']['windows'][0]['kind']='separate_start'
        f['benchmark']['experiment'].update(local_pose='wheel',alignment_mode='shadow')
        f['local']=[dict(robot_id='rover_a',samples=10,position_rmse_m=.5,rotation_rmse_deg=3.,turn_yaw={
                   'left':dict(pairs=4,rmse_deg=3.), 'right':dict(pairs=0,rmse_deg=None)})]
        g=copy.deepcopy(f);g['run_id']=g['benchmark']['run_id']='scan';g['benchmark']['experiment']['local_pose']='scan'
        a,b=self.save('wheel',f),self.save('scan',g)
        result=compare([a,b]); self.assertEqual(result['pair_warnings'],[])
        output=show(result)
        for text in ('local pose scan','alignment shadow','private [separate_start','left 3.0° (n=4)','right —° (n=0)'):
            self.assertIn(text,output)
        g['run_id']=g['benchmark']['run_id']='auto';g['benchmark']['experiment']['alignment_mode']='automatic'
        self.assertIn('local_pose, alignment_mode vary',show(compare([a,self.save('auto',g)])))


if __name__=='__main__':
    unittest.main()
