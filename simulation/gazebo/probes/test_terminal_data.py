import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from terminal_data import FLEET, INDICES, jobs, truth


class Intake(unittest.TestCase):
    def test_require_complete_unique_queue(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for i in reversed(INDICES):
                np.savez(folder/f'{i}.npz',index=i,robot=FLEET[i%4],block=0)
            rows = jobs(folder)
            self.assertEqual(len(rows),120)
            self.assertEqual([r[0] for r in rows],INDICES)
            np.savez(folder/'repeat.npz',index=0,robot='rover_a',block=0)
            with self.assertRaisesRegex(ValueError,'duplicate'):
                jobs(folder)

    def test_do_not_mix_receipts_or_world_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/'truth.json').write_text(json.dumps({'a':dict(pixels='wrong')}))
            with self.assertRaisesRegex(ValueError,'inventory'):
                truth(folder,[dict(id='b')])
            with self.assertRaisesRegex(ValueError,'telemetry'):
                truth(folder,[dict(id='a',rgb=np.zeros((4,4,3),np.uint8),depth=np.zeros((4,4)))])
