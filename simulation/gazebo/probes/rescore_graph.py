"""Retrospective graph experiment on one completed, explicitly named simulation.

The three non-oracle selectors never receive labels or Gazebo poses. We keep
local odometry and the production solver fixed; only active cross-rover edges
vary. No replay backend is attached to a writable evidence store.
"""
import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np

if __package__:
    from .appearance_audit import assess
    from .hypothesis_probe import select_edges
    from .retain_probe_truth import APP, add_snapshot, snapshot_for_frames
else:
    from appearance_audit import assess
    from hypothesis_probe import select_edges
    from retain_probe_truth import APP, add_snapshot, snapshot_for_frames
sys.path.insert(0, str(APP))
from collab_backend import Backend
from collab_evaluation import error, rigid, rmse, mount


def relative_errors(backend, truth, window=None, *, matched=None):
    """Same nearest-capture convention as SimulationEvaluator, restricted to optional hold."""
    poses, by_source = {}, {}
    # The production evaluator determines source order from *all* frames before
    # filtering for truth. Preserve its direction even if only a tail survived:
    # SE(3) translation error is not invariant when both operands are inverted.
    for f in sorted(backend.keyframes.values(), key=lambda v:(v["stamp_ns"],v["id"])):
        group=by_source.setdefault(f["source_id"], [])
        key = f["id"]
        if window and not window["start_ns"] <= f["stamp_ns"] <= window["end_ns"]:
            continue
        if key not in truth:
            continue
        packet = backend.submaps[f["submap_id"]]
        if not packet["aligned"]:
            continue
        group.append(f)
        poses[key] = packet["T_world_submap"] @ f["T_submap_camera"]
    values = []
    if len(by_source) == 2 and all(by_source.values()):
        left, right = by_source.values()
        for a in left:
            b = min(right,key=lambda f:abs(f["stamp_ns"]-a["stamp_ns"]))
            i,j = a["id"], b["id"]
            values.append(error(np.linalg.inv(poses[j]) @ poses[i], np.linalg.inv(truth[j]) @ truth[i]))
            if matched is not None:
                matched.append([[f["robot_id"],f["id"],f["stamp_ns"]] for f in (a,b)])
    return dict(pairs=len(values), translation_rmse_m=rmse([v[0] for v in values]),
                rotation_rmse_deg=rmse([v[1] for v in values]))


def load_truth(sim_dir, backend, mode):
    frames={k:(f['robot_id'],f['stamp_ns']) for k,f in backend.keyframes.items()}
    file=sim_dir/'probe-keyframe-truth.json'
    if mode=='observer' or (mode=='auto' and file.is_file()):
        probe=json.loads(file.read_text())
        if probe['run_id']!=sim_dir.name or probe['schema']!=1:
            raise ValueError('Truth export/recording run mismatch')
        if probe['associated']!=len(probe['frames']):
            raise ValueError('Invalid truth export counts')
        truth={}
        for key,row in probe['frames'].items():
            if frames.get(key)!=(row['robot'],row['stamp_ns']):
                raise ValueError('Truth export frame identity mismatch')
            truth[key]=rigid(row['T_world_camera'])
        return truth,'observer_at_capture',None
    data=json.loads((sim_dir/'truth.json').read_text())
    poses={r:{} for r in ('rover_a','rover_b')}
    add_snapshot(data,sim_dir.name,poses)
    scene=json.loads((sim_dir/'world'/'scene.json').read_text())
    bindings=snapshot_for_frames(frames,poses,{r:mount(scene['robots'][r]['camera_optical']) for r in poses})
    bounds={r:[min(v),max(v)] if v else None for r,v in poses.items()}
    return {k:rigid(row['T_world_camera']) for k,row in bindings.items()},'saved_rolling_tail_only',bounds


def run(sim_dir, truth_mode='auto'):
    if not re.fullmatch(r'[0-9]{8}-[0-9]{6}-[0-9]+',sim_dir.name):
        raise ValueError('Expected an explicit timestamped simulation directory')
    recording = APP/".runtime"/"collaboration"/("benchmark-"+sim_dir.name)/"evidence"
    for p in ("evaluation.json","state.json"):
        if not (recording/p).is_file():
            raise ValueError("Expected an existing finished recording")
    report = json.loads((recording/"evaluation.json").read_text())
    bench = report["benchmark"]
    if (report["run_id"]!=sim_dir.name or bench.get('run_id')!=sim_dir.name
            or bench["status"]!="completed" or not bench["protocol_clean"]
            or not bench["complete_telemetry"]):
        raise ValueError("Expected clean complete benchmark")
    backend = Backend.replay(recording)
    if backend.store_dir is not None or any(e["kind"] not in ("loop","odometry") for e in backend.constraints.values()):
        raise ValueError("Expected detached replay without external anchors")
    edges = {k:e for k,e in backend.constraints.items() if e["kind"]=="loop"}
    live = [k for k,e in edges.items() if e["active"]]
    verdicts = {}
    for k,e in edges.items():
        a,b = (backend.keyframes[e[x]] for x in ("source_frame","target_frame"))
        verdicts[k] = assess(a,b,e["T_targetcamera_sourcecamera"])["verdict"]
    keep = [k for k,v in verdicts.items() if v=="no_veto"]
    hypotheses = select_edges(backend)
    guarded = select_edges(backend, eligible_ids=keep)
    # Only AFTER unlabelled selections: open independent observations for scoring.
    truth, scope, bounds = load_truth(sim_dir,backend,truth_mode)
    def correct(k):
        e = edges[k]; a,b=e["source_frame"],e["target_frame"]
        if a not in truth or b not in truth:
            return None
        d,angle = error(np.asarray(e["T_targetcamera_sourcecamera"]), np.linalg.inv(truth[b]) @ truth[a])
        return d<=.1 and angle<=5
    meetings = [w for w in bench["windows"] if w["kind"]=="rendezvous" and w["status"]=="closed"]
    if len(meetings)!=2: raise ValueError("Expected two scheduled encounters")
    first_meeting = [k for k,e in edges.items() if all(meetings[0]["start_ns"]<=
              backend.keyframes[e[x]]["stamp_ns"]<=meetings[0]["end_ns"] for x in ("source_frame","target_frame"))]
    oracle = [k for k in first_meeting if correct(k) is True][:1]
    arms = dict(recorded_active=live, no_inter_rover_edges=[],
                appearance_filter_recorded_active=[k for k in live if k in keep],
                independent_consensus=hypotheses["ids"], appearance_and_consensus=guarded["ids"],
                oracle_first_true_gallery_edge=oracle,
                diagnostic_first_gallery_edge_by_phase=first_meeting[:1])
    out, computed, final_frame_pairs = {}, {}, []
    for name, ids in arms.items():
        chosen=set(ids)
        if name.startswith(('oracle_','diagnostic_')) and not ids:
            out[name]=dict(status='unavailable',reason='No eligible first-encounter edge with associated truth'
                           if name.startswith('oracle_') else 'No retained first-encounter edge')
            continue
        key=frozenset(chosen)
        if key in computed:
            out[name]=dict(same_edges_as=computed[key],selected=len(chosen))
            continue
        computed[key]=name
        for k,e in edges.items(): e["active"]=k in chosen
        backend._optimize()
        scores=[correct(k) for k in ids]
        out[name]=dict(selected=len(chosen),correct=scores.count(True),wrong=scores.count(False),
                       unscored=scores.count(None),ids=ids,available_captures=relative_errors(backend,truth),
                       final_return=relative_errors(backend,truth,meetings[-1],
                                    matched=final_frame_pairs if not final_frame_pairs else None))
    return dict(schema=1, run_id=sim_dir.name, experiment=bench["experiment"],
                terminal_coverage=report["coverage"], stored_frames=len(backend.keyframes),
                truth_scope=scope,truth_sample_intervals_ns=bounds,truth_frames=len(truth),
                retained_loops=len(edges), frozen_event_counts=bench["overall"]["counts"], arms=out,
                first_gallery_event_counts=meetings[0]["counts"], retained_first_gallery_edges=len(first_meeting),
                final_return_frame_pairs=final_frame_pairs,
                visual={s:sum(v==s for v in verdicts.values()) for s in set(verdicts.values())},
                selection_notes={"independent_consensus":hypotheses["reason"],
                                 "appearance_and_consensus":guarded["reason"]},
                caveat="Terminal checkpoint, not online replay. Available-capture RMSE is for associated frames only; with a rolling tail this is NOT whole-route RMSE. First-gallery oracle requires individual pose truth to choose a correct edge. Phase diagnostic chooses the first saved verified gallery edge by route label, whether correct or not. Final return is held out from both first-gallery selections, not from consensus. Zero scored pairs is unavailable, not perfect alignment.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("sim_dir",type=Path)
    p.add_argument("--truth-source",choices=('auto','observer','tail'),default='auto')
    args=p.parse_args()
    print(json.dumps(run(args.sim_dir,args.truth_source),indent=2,allow_nan=False))
