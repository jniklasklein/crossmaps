"""Controlled extent ablation: one parameter, same local origins and sensors."""
import argparse
from pathlib import Path
from unittest.mock import patch

import terminal_data
from terminal_eval import CACHE


def extract(folder,out):
    import collab_config

    original = collab_config.load_config

    def scaled(path):
        cfg = original(path)
        # 150 m extra on each side, a whole number of native grid and voxel cells.
        cfg['perception']['parameters']['grid_size_m'] = 320.0
        return cfg

    out.mkdir()
    for name in ('captures',CACHE,'truth.json'):
        (out/name).symlink_to((folder/name).resolve(strict=True))
    with patch.object(collab_config,'load_config',scaled):
        terminal_data.extract(out)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('out',type=Path)
    extract(**vars(parser.parse_args()))
