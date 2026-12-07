"""Guardrails for the dense experimental camera-ID judge."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent/'probes'))
from compare_warp_camera_ids import assess, compare_owners, decode, fill_untouched


class CameraWarpTests(unittest.TestCase):
    def test_fill_cannot_erase_or_resolve_an_explicit_native_decision(self):
        raw=np.array([[0, -1, 4, -5]],np.int32)
        native=np.array([[0, 0, 11, 0]],np.int32)
        predicted=np.array([[9, 8, 7, 6]],np.int32)
        np.testing.assert_array_equal(fill_untouched(native, raw, predicted),[[9,0,11,0]])

    def test_palette_slots_are_not_ids_and_tentatives_abstain(self):
        lut={}
        first=decode(np.array([[1, 2, -3, -1, 0]]),['pot','can'],lut)
        next_frame=decode(np.array([[2, 1, -2, -1, 0]]),['can','pot'],lut)
        np.testing.assert_array_equal(first,next_frame)
        self.assertEqual(list(first[0,2:]),[0,0,0])

    def test_joined_neighbors_penalized_and_absence_remains_in_denominator(self):
        gt=np.array([[1]*12+[2]*12])
        info,diag=assess(np.ones_like(gt),gt,{1,2})
        self.assertEqual(diag['same_dominant_pot_pairs'],1)
        self.assertEqual(diag['minority_pot_pixels_under_mixed_owner'],12)
        self.assertEqual(sorted(v['iou'] for v in info.values()),[0,0.5])
        none,_=assess(np.zeros_like(gt),gt,{1,2})
        transition=compare_owners(info,none)
        self.assertEqual(sum(r['opportunities'] for r in transition.values()),2)
        self.assertEqual(sum(r['missing_to'] for r in transition.values()),2)
        self.assertEqual(assess(np.zeros_like(gt),-np.ones_like(gt),set())[0],{})
