"""Optional evaluation observer for a named live benchmark. No ROS, TF or mapper writes.

Collect a bounded, temporary pose history in RAM and export ONLY capture-time
optical poses for keyframes in the finished recording. This file is never an
estimator input. Refuses to append to or overwrite an earlier experiment.
"""
import argparse
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time

import numpy as np

SIM = Path(__file__).resolve().parents[1]
APP = SIM.parents[1] / "crossmaps_dino_experimental"
sys.path.insert(0, str(APP))
from collab_evaluation import associate, mount, rigid


def snapshot_for_frames(frames, poses, mounts):
    histories = {r: sorted(rows.items()) for r, rows in poses.items()}
    result = {}
    for key, (robot, stamp) in frames.items():
        tf = associate(histories[robot], stamp)
        if tf is not None:
            result[key] = {"robot": robot, "stamp_ns": stamp,
                           "T_world_camera": (tf @ mounts[robot]).tolist()}
    return result


def add_snapshot(data, run_id, poses):
    """Accept startup (empty tables) and normal shutdown, never a clock reset."""
    if data.get('run_id') != run_id or data.get('schema') != 1:
        raise ValueError('Truth snapshot belongs to a different run or schema')
    if not data.get('valid') and data.get('error') != 'Ground-truth collector stopped':
        raise ValueError(f"Unusable truth history: {data.get('error')}")
    table = data['robots']
    if set(table) != set(poses):
        raise ValueError('Wrong truth sources')
    for robot, history in poses.items():
        rows = table[robot]
        if not isinstance(rows,list) or len(rows)>300:
            raise ValueError('Invalid truth snapshot size')
        previous = -1
        for row in rows:
            stamp = row['stamp_ns']
            if type(stamp) is not int or stamp<=previous:
                raise ValueError('Invalid or unordered truth stamps')
            previous = stamp
            if stamp not in history:
                if len(history)>=6000:
                    raise ValueError('Exceeded bounded diagnostic history')
                history[stamp]=rigid(row['T_world_base'])


def atomic_export(dest, payload):
    """Readers see either no export or a complete file; no replacement."""
    with tempfile.NamedTemporaryFile(mode='w',dir=dest.parent,delete=False) as temp:
        name = Path(temp.name)
        try:
            json.dump(payload,temp,separators=(',',':'),allow_nan=False)
            temp.flush()
            os.link(name,dest)
        finally:
            name.unlink(missing_ok=True)


def observe(sim_dir, timeout=650):
    run_id = sim_dir.name
    if not re.fullmatch(r"[0-9]{8}-[0-9]{6}-[0-9]+", run_id):
        raise ValueError("Expected one explicit timestamped simulation directory")
    recording = APP / ".runtime" / "collaboration" / ("benchmark-" + run_id) / "evidence"
    dest = sim_dir / "probe-keyframe-truth.json"
    if dest.exists():
        raise ValueError("Refusing to replace an existing probe export")
    poses = {"rover_a": {}, "rover_b": {}}
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        # The scorer may finish before a final ground-truth snapshot marks the
        # collector stopped. Always inspect both signals, including at shutdown.
        try:
            data = json.loads((sim_dir / "truth.json").read_text())
        except FileNotFoundError:
            data = None
        if data is not None:
            add_snapshot(data, run_id, poses)
        try:
            report = json.loads((recording / "evaluation.json").read_text())
        except FileNotFoundError:
            report = {}
        benchmark = report.get("benchmark") or {}
        if benchmark.get('run_id') not in (None,run_id) or report.get('run_id') not in (None,run_id):
            raise ValueError("Evaluation/collector identity mismatch")
        if report.get("terminal_sample") or benchmark.get('status') in ('completed','failed','cancelled'):
            if (report.get("run_id") != run_id or benchmark.get("run_id") != run_id
                    or benchmark.get("status") != "completed"):
                raise ValueError("No completed trial for this truth history")
            break
        time.sleep(1)
    else:
        raise TimeoutError("Timed out waiting for a completed report")
    scene = json.loads((sim_dir / "world" / "scene.json").read_text())
    mounts = {r:mount(scene["robots"][r]["camera_optical"]) for r in poses}
    state = json.loads((recording / "state.json").read_text())
    frames = {}
    for robot, source in state["robots"].items():
        for key in state["sessions"][source]["keyframe_ids"]:
            if not re.fullmatch("[a-f0-9]{20}", key) or key in frames:
                raise ValueError("Unexpected or duplicate frame ID")
            with np.load(recording / f"frame-{key}.npz", allow_pickle=False) as f:
                meta = json.loads(str(f["metadata"]))
            if (meta["id"],meta["source_id"],meta["robot_id"]) != (key,source,robot):
                raise ValueError("Mixed frame identity")
            frames[key] = robot, meta["stamp_ns"]
    matched = snapshot_for_frames(frames, poses, mounts)
    payload = dict(schema=1, run_id=run_id, retained=len(frames),
                   associated=len(matched), frames=matched)
    atomic_export(dest, payload)
    print(f"{run_id}: independent capture-time poses for {len(matched)}/{len(frames)} frames", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sim_dir", type=Path)
    observe(p.parse_args().sim_dir)
