"""E28 feature extraction. Share the E10 production PerceptionFleet adapter.
No changed mapper parameters. Extend only the roster for four-agent input.
"""
from pathlib import Path
import argparse
import json
from unittest.mock import patch

from indoor_motion28 import STRIDE, HZ
import s3e_extract


def extract(folder):
    motion = json.loads((folder/'motion.json').read_bytes())
    if (motion['name'] != folder.name or motion['status'] != 'complete'
            or motion['stride'] != STRIDE or motion['hz'] != HZ):
        raise ValueError('Mismatched or interrupted motion stream')
    roster = {a['robot']:a['robot'] for a in motion['agents']}
    expected = {f"{a['robot']}_{i:05d}.npz" for a in motion['agents']
                for i in range(0,a['frames'],STRIDE)}
    if expected != {p.name for p in (folder/'captures').glob('*.npz')}:
        raise ValueError('Missing or extra camera keyframe')
    with patch.object(s3e_extract, 'ROBOTS', roster):
        s3e_extract.features(folder)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path)
    extract(cli.parse_args().folder)
