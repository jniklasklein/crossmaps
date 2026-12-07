from pathlib import Path
from collections import Counter
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).parent/'probes'))
from compare_warp_shared import bind_measured, strict_cutoff, warp_edits
from score_entities import uid


def frame(fid, owner=None, robot='A', session='one'):
    return dict(id=str(fid),stamp_ns=fid,robot_id=robot,session_id=session,surfaces=[
        dict(local_id='1',entity_id=owner,points_camera=np.ones((4,3)),dino=None,clip=None,quality=.8)])


class SharedWarpTests(unittest.TestCase):
    def test_only_previously_native_owner_and_same_measured_capture(self):
        x,y=frame(1,'7'),frame(2)
        self.assertEqual(warp_edits([x,y],[x,frame(2,'7')]),{('2','1'):'7'})
        self.assertIsNone(y['surfaces'][0]['entity_id'])
        for z in (frame(2,'8'),frame(2,'7',robot='B'),frame(2,'7',session='two'),frame(3,'7')):
            with self.assertRaises(ValueError):warp_edits([x,y],[x,z])
        z=frame(2,'7');z['surfaces'][0]['points_camera']*=2
        with self.assertRaisesRegex(ValueError,'support'):warp_edits([x,y],[x,z])

    def test_no_overwrites_duplicates_or_unmeasured_owner_in_new_session(self):
        prior=frame(1,'7')
        with self.assertRaises(ValueError):warp_edits([prior,frame(2,'2')],[prior,frame(2,'7')])
        with self.assertRaises(ValueError):warp_edits([prior,frame(2,session='next')],[prior,frame(2,'7',session='next')])
        bad=frame(2);bad['surfaces']*=2
        with self.assertRaises(ValueError):warp_edits([prior,bad],[prior,bad])

    def test_native_late_binding_wins_and_edits_do_not_chain(self):
        native={('f','1'):'9',('f','2'):'8'}
        result,counts=bind_measured(native,{('f','1'):'7',('f','2'):'8',('f','3'):'1'})
        self.assertEqual(result,{**native,('f','3'):'1'})
        self.assertEqual(counts,dict(native_conflict_kept=1,already_assigned=1,added=1))
        self.assertNotIn(('f','3'),native)

    def test_strict_cutoff_separates_published_direct_votes_and_warp_attribution(self):
        frames=[frame(1,'7'),frame(2,'9','B'),frame(3,None),frame(4,'9','B')]
        changed=[*frames[:2],frame(3,'7'),frames[3]]
        roster={uid('entity',r,'one',o):'shared' for r,o in [('A','7'),('B','9')]}
        cohort=dict(rows=[],visibility={'A':{},'B':{}},point_votes={})
        for f in frames:
            fid,r=f['id'],f['robot_id']
            cohort['rows'].append(dict(frame=fid,raw_sid='1',raw_eid=f['surfaces'][0]['entity_id'],robot=r,session='one'))
            cohort['point_votes'][fid,'1']=(Counter(crate=8),8)
            cohort['visibility'][r][fid]={'crate'}
        published=[(f['id'],list(roster.items()) if i==1 else []) for i,f in enumerate(frames)]
        result=strict_cutoff(cohort,frames,changed,(roster,roster),published)
        for name in ('recorded_published','control_terminal_roster','warp_terminal_original_direct_votes'):
            self.assertEqual(result[name]['states'],{'one_local':1})
        self.assertEqual(result['warp_terminal_including_derived_assignments']['states'],{'shared':1})


if __name__=='__main__':unittest.main()
