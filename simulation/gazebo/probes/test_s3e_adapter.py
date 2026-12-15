import sqlite3
import unittest

import numpy as np

from s3e_adapter import inventory, pair_indices, TYPES
from s3e_extract import ground_origin


class Adapter(unittest.TestCase):
    def test_synchronization(self):
        scale = 1_000_000
        l = [i*scale for i in [0,100,200,300,400]]
        r = [i*scale for i in [3,199,305,406]]
        self.assertEqual(list(pair_indices(l,r)), [(0,0),(2,1),(3,2)])
        self.assertEqual(list(pair_indices([],r)), [])
        with self.assertRaises(ValueError):
            list(pair_indices([0,5*scale],r))
        with self.assertRaises(ValueError):
            list(pair_indices(l,r[::-1]))

    def test_allowlist(self):
        db = sqlite3.connect(':memory:')
        self.addCleanup(db.close)
        db.execute('create table topics(id, name, type, serialization_format)')
        db.execute('create table messages(id, timestamp, topic_id)')
        extras = {'lidar':'PointCloud2','fix':'NavSatFix','other':'CompressedImage'}
        for i,(suffix,msg) in enumerate({**TYPES,**extras}.items()):
            db.execute('insert into topics values (?,?,?,?)',
                       (i, '/Alpha/'+suffix, 'sensor_msgs/msg/'+msg, 'cdr'))
            db.execute('insert into messages values (?,?,?)', (i,100,i))
        self.assertEqual(inventory(db,'Alpha'), [[(100,i)] for i in range(3)])
        db.execute("update topics set type='other' where id=0")
        with self.assertRaises(ValueError):
            inventory(db,'Alpha')

    def test_camera_datum(self):
        k = np.array([[80.,0,40],[0,80.,40],[0,0,1]])
        r = np.array([[0,0,1],[-1,0,0],[0,-1,0.]])
        v = np.indices((80,80))[0]
        depth = .72*80 / np.maximum(v-40,1)
        self.assertAlmostEqual(ground_origin(depth,k,r),.72)
        with self.assertRaises(ValueError):
            ground_origin(depth*0,k,r)


if __name__ == '__main__':
    unittest.main()
