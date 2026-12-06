import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).parent/'probes'))
from export_boundary_map import EvidenceCloud,save,VERTEX


class EvidenceExportTests(unittest.TestCase):
    def test_duplicate_points_cannot_turn_one_capture_into_two(self):
        c=EvidenceCloud(10)
        c.add(np.array([[.011,0,0],[.012,0,0],[.082,0,0],[.122,0,0]]),
              np.array([1,1,1,-5]),np.array([1,1,1,-5]),np.array([2,1,0,2]),1)
        c.add(np.array([[.013,0,0],[.043,0,0]]),np.array([2,1]),np.array([2,1]),np.array([3,2]),2)
        v=c.vertices(np.array([[0,0,0],[1,2,3],[4,5,6]],np.uint8))
        self.assertEqual(v['trust'].tolist(),[0,2,1])
        self.assertEqual(v['shared_id'].tolist(),[0,1,1])
        self.assertEqual(v['captures'].tolist(),[2,1,1])
        self.assertEqual(v['source_bits'].tolist(),[3,2,1])
        self.assertEqual(v['red'].tolist()[:2],[240,1])

    def test_budget_byte_layout_and_no_overwrite(self):
        xyz=np.column_stack((np.linspace(0.,10.,150),np.zeros(150),np.zeros(150)))
        owner=np.ones(150,np.int32)
        clouds=[]
        for order in ((0,1),(1,0)):
            c=EvidenceCloud(12)
            for i in order:
                idx=slice(i*75,(i+1)*75)
                c.add(xyz[idx],owner[idx],owner[idx],owner[idx],1)
            clouds.append(c.vertices(np.zeros((2,3),np.uint8)))
            self.assertTrue(c.trimmed)
        np.testing.assert_array_equal(*clouds)
        with TemporaryDirectory() as temp:
            out=Path(temp)/'map';save(out,clouds[0],{})
            data=(out/'boundaries.ply').read_bytes()
            header,body=data.split(b'end_header\n')
            self.assertIn(b'element vertex 12\n',header)
            self.assertEqual(len(body),12*VERTEX.itemsize)
            self.assertEqual(json.loads((out/'manifest.json').read_bytes())['ply_sha256'],hashlib.sha256(data).hexdigest())
            with self.assertRaises(ValueError):save(out,clouds[0],{})

    def test_withdrawn_vote_marks_same_named_cell_disputed_without_invented_id(self):
        c=EvidenceCloud(1)
        c.add(np.array([[.01,0.,0.]]),np.array([1]),np.array([0]),np.array([4]),1)
        v=c.vertices(np.zeros((2,3),np.uint8))
        self.assertEqual(v['trust'].tolist(),[0])
        self.assertEqual(v['shared_id'].tolist(),[1])


if __name__=='__main__':unittest.main()
