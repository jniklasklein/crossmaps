from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

from terminal_coverage import profile, summary
from terminal_extent import CACHE, extract
from test_terminal_eval import frame


class ExtentTest(unittest.TestCase):
    def test_silent_field_loss_is_measurable(self):
        frames = [frame('a1',x) for x in (0,-10,10,66)]
        narrow = summary(profile(frames,20.))
        self.assertEqual(narrow['inside'],2)
        self.assertEqual(narrow['with_nodes'],0)
        self.assertEqual(summary(profile(frames,320.))['inside'],4)

    def test_keep_same_sensor_pose_and_label_inputs(self):
        def config(_):
            return {'perception':{'parameters':{'voxel_size_m':0.15}}}
        cfg = types.SimpleNamespace(load_config=config)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            out = directory/'new'
            (directory/'captures').mkdir()
            (directory/CACHE).touch()
            (directory/'truth.json').touch()

            def run(folder):
                for key in ('captures',CACHE,'truth.json'):
                    self.assertTrue((folder/key).samefile(directory/key))
                self.assertEqual(cfg.load_config(None)['perception']['parameters'],
                                 dict(grid_size_m=320.,voxel_size_m=.15))
            with patch.dict('sys.modules',collab_config=cfg), patch('terminal_data.extract',run):
                extract(directory,out)
                self.assertIs(cfg.load_config,config)
                with self.assertRaises(FileExistsError):
                    extract(directory,out)
