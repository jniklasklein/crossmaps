"""Resume a complete E28 replay without changing the registered method.

Use from the project root in the offline benchmark environment. One process
per stage keeps ROS and GPU lifetimes separate from geometry and the judge.
"""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

from indoor_predict28 import SCENES, ROOT, fingerprint, stream
from indoor_arms28 import read_predictions

REPORT = ROOT.parent/'baselines/object-guided-indoor-20261217'
DATA = ROOT.parents[2]/'data'


def check():
    if fingerprint() != json.loads((REPORT/'frozen.json').read_bytes()):
        raise RuntimeError('E28 implementation changed; use original inputs and source')


def source(name):
    return DATA/('AriaMultiagent' if name.startswith('room') else 'ReplicaMultiAgentPlus')/name


def execute(work, name, stage, *args):
    check()
    start = time.monotonic()
    print(name, stage, 'start', time.ctime(), flush=True)
    with (work/(name+'-'+stage+'.log')).open('a') as output:
        subprocess.run([sys.executable,'-u','-m','indoor_'+stage+'28',*args],
                       stdout=output, stderr=subprocess.STDOUT,check=True)
    print(name, stage, 'elapsed', round(time.monotonic()-start,1), flush=True)
    check()


def prepare(work, name):
    out = work/name
    if not out.exists():
        execute(work,name,'motion',source(name),out)
    status = json.loads((out/'motion.json').read_bytes())['status']
    if status != 'complete':
        print(name, 'tracking interrupted, full trial unsuccessful',flush=True)
        return
    if not (out/'features').exists():
        execute(work,name,'features',out)
    if not (out/'predictions').exists():
        execute(work,name,'predict',out)
    seal,_ = read_predictions(out/'predictions')
    if stream(out, images=False)[2] != seal['inputs']:
        raise ValueError('Captured inputs changed')
    print(name, 'all six predictions sealed', flush=True)


def run_all(work):
    check()
    work.mkdir(exist_ok=True)
    with (work/'active.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in SCENES:
            prepare(work, name)
        execute(work,'all','evaluate',work)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('work', type=Path)
    run_all(cli.parse_args().work)
