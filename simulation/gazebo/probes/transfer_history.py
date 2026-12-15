"""E10 post hoc: trace frozen scene vetoes to their supporting images.

Never feed a reference pose to a decision arm. After replay, repeat only
the affected patch tests at the reference pose on the very same images.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from transfer_score import bind, ev, label, references
from collab_scene_context import assess as pair_check


class Trace(ev.MajorityHistory):
    def _contradiction(self, i, j, pose):
        if super()._contradiction(i,j,pose):
            self.trigger = i,j,pose
            return True
        return False

    def trace(self, q, t, estimate, recorded):
        self.trigger = None
        check = self.assess(q,t,estimate)
        if (not check['veto'] or check['pair_veto'] != recorded['pair']
                or check['extra'] != recorded['extra']):
            raise ValueError('Frozen veto not reproduced')
        if check['pair_veto']:
            return q,t,estimate
        return self.trigger


def conflict(source, target, pose, propagated):
    check = pair_check(source, target, pose)
    majority = 2*check['conflicts'] > check['tested']
    return dict(veto=bool(check['veto'] and (not propagated or majority)),
                conflicts=check['conflicts'], tested=check['tested'])


def relative(ref, i, j):
    if ref[i] is None or ref[j] is None:
        return None
    return np.linalg.inv(ev.rigid(ref[j])) @ ev.rigid(ref[i])


def run(folder):
    replay = folder/'replay.json'
    packet = json.loads(replay.read_bytes())
    all_frames = {f['id']:f for f in bind(folder,packet)}
    ids = packet['order']
    history = Trace([all_frames[name] for name in ids])
    full = set(map(tuple, packet['results']['full']['order']))
    traces = []
    for row in packet['fits']:
        if not (row['ok'] and row['veto']['scene'] and tuple(row['pair']) in full):
            continue
        q,t = [ids[k] for k in row['pair']]
        estimate = ev.rigid(row['T_target_source'])
        trigger = history.trace(q,t,estimate,row['veto'])
        traces.append((q,t,estimate,*trigger))

    report = dict(replay_sha256=ev.sha(replay))
    for name,ref in references(folder,json.loads((folder/'adapter.json').read_bytes())):
        records = []
        for q,t,estimate,i,j,pose in traces:
            gt = relative(ref,i,j)
            moved = (i,j)!=(q,t)
            views = all_frames[i],all_frames[j]
            records.append(dict(seed=[q,t], trigger=[i,j], propagated=moved,
                seed_error=label(dict(ok=True,T_target_source=estimate),relative(ref,q,t)),
                trigger_error=label(dict(ok=True,T_target_source=pose),gt),
                measured=conflict(*views,pose,moved),
                reference=conflict(*views,gt,moved) if gt is not None else None))
        report[name] = records
    with (folder/'history.json').open('x') as out:
        json.dump(ev.plain(report),out,indent=2,allow_nan=False)
        out.write('\n')
    print(len(traces),'scene vetoes traced')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    run(**vars(parser.parse_args()))
