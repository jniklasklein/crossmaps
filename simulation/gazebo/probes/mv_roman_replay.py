"""Replay E13 multi-view street objects at the E12 per-pair packet limits."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from collab_retrieval_exchange import _encode_evidence
import s3e_replay as e9
import mv_roman_graph as graph


def caps(frames):
    """Reconstruct E12's earliest targets per direction per peer location."""
    selected,selection = e9.survey(frames)
    jobs = e9.ev.jobs(selected)
    lookup = {f['id']:i for i,f in enumerate(selected)}
    order = {(lookup[q],lookup[t]):n for n,(q,t) in enumerate(jobs)}
    robots = [f['robot_id'] for f in selected]
    visits = e9.sparse.clusters(selected)
    sizes = {t:len(_encode_evidence(selected[t])) for t in {t for _,t in order}}

    def budget(pairs):
        targets = {t for _,t in pairs}
        return dict(checks=len(pairs),packets=len(targets),bytes=sum(sizes[i] for i in targets))

    first = e9.e8.cold_start(order,robots,visits)
    earliest = {}
    four = []
    for q,t in order:
        targets = earliest.setdefault((robots[q],visits[t]),set())
        if len(targets)<4:
            targets.add(t)
        if t in targets:
            four.append((q,t))
    return dict(cold=budget(first),early4=budget(four),full=budget(order))


def blind(frames,ceiling):
    actors = sorted({f['robot_id'] for f in frames})
    if len(actors)!=2:
        raise ValueError('Two independent input streams required')
    packets = [graph.packet(graph.summarize([f for f in frames if f['robot_id']==r]))
               for r in actors]
    return graph.evaluate(packets,ceiling)


def replay(folder,descriptors):
    frames = e9.load(folder,features=not descriptors)
    if descriptors:
        with np.load(descriptors,allow_pickle=False) as data:
            if data['ids'].tolist()!=[f['id'] for f in frames] or (
                    data['inputs'].tolist()!=[f['input_sha256'] for f in frames]):
                raise ValueError('Not the E12 samples')
            for f,vec in zip(frames,data['global_descriptors'],strict=True):
                f.update(global_descriptor=vec,feature_space_id='dinov2_vits14')
    budgets = caps(frames)
    result = blind(frames,budgets['cold']['bytes'])
    return frames,dict(frames=len(frames),budgets=budgets,result=result,
                       adapter=e9.ev.sha(folder/'adapter.json'))


def run(folder,descriptors,out):
    if out.exists():
        raise FileExistsError(out)
    frames,result = replay(folder,descriptors)
    frozen = json.dumps(e9.ev.plain(result),sort_keys=True,allow_nan=False)
    report = json.loads(frozen)
    report['decision_sha256'] = sha256(frozen.encode()).hexdigest()
    from mv_roman_score import scores
    refs = {k:json.loads((folder/(k+'.json')).read_bytes())
            for k in ('reference','reference_lidar')}
    report['scores'] = e9.ev.plain(scores(report['result'].get('estimates',[]),frames,refs))
    with out.open('x') as stream:
        json.dump(report,stream,separators=(',',':'),allow_nan=False)
        stream.write('\n')
    print(report['frames'],report['budgets'],report['result'].get('bytes'),
          report['result'].get('primary',{}).get('accepted'))
    for k,v in report['scores'].items():
        print(k,v['scored'],v['within_10cm_5deg'],v['within_1m_5deg'],np.round(v['rmse'],4))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--descriptors',type=Path)
    run(**vars(parser.parse_args()))
