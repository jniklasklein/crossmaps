"""Paired checkpoint rescore: change only the cross-rover evidence gate.

Both arms use the identical restored graph, captures, effective local IDs and
saved decisions. This measures the present eligibility of the checkpoint's
links, not what a fresh chronological run would have decided in the past.
Truth is loaded only AFTER both arms have finished forming associations.
"""
import argparse
import copy
import json
from pathlib import Path
import sys

from score_entities import APP, evaluate
sys.path.insert(0,str(APP))
from collab_backend import Backend


def compare(sim_dir):
    run_id=sim_dir.name
    folder=APP/'.runtime'/'collaboration'/('benchmark-'+run_id)/'evidence'
    # Validate the explicit run before opening a Backend (which would otherwise
    # initialise an empty directory on a typo).
    if not (folder/'state.json').is_file() or not (sim_dir/'probe-keyframe-truth.json').is_file():
        raise ValueError('Need completed capture truth and the original saved checkpoint')
    checkpoint=json.loads((folder/'state.json').read_bytes())
    backend=Backend.replay(folder)
    better=backend._paired_witness

    def pooled_only(a,b):
        # The historical gate used unioned point support and diversity in
        # both local frame lists; it did not require the diverse frames to
        # be the same ones which contributed matching evidence.
        diverse=all(any(backend._distinct_views(backend.keyframes[x],backend.keyframes[y])
                        for i,x in enumerate(k['frames']) for y in k['frames'][:i])
                    for k in (a,b))
        return [(x,y,0.) for x in a['frames'] for y in b['frames']],diverse
    arms={}
    for mode, test in [('pooled',pooled_only),('paired_witness',better)]:
        backend.entity_links=copy.deepcopy(checkpoint['entity_links'])
        backend.entity_registry=copy.deepcopy(checkpoint['entity_registry'])
        backend._paired_witness=test
        backend._update_entities()
        arms[mode]=dict(schema=1,run_id=run_id,sample='checkpoint_replay_'+mode,
                        entity_links=copy.deepcopy(list(backend.entity_links.values())),
                        global_entities=[dict(id=g['id'],members=g['members']) for g in backend._entity_cache])
    result={}
    for mode,graph in arms.items():
        res=evaluate(sim_dir,entity_ids=backend.inferred_memberships,identity_snapshot=graph)
        result[mode]=res['collaborative']
    return dict(run_id=run_id,scope='checkpoint_counterfactual',checkpoint_frames=len(backend.keyframes),
                scored_frames=res['frames'],inferred_local_assignments=len(backend.inferred_memberships),arms=result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('sim_dir',type=Path)
    print(json.dumps(compare(p.parse_args().sim_dir),indent=2,allow_nan=False))
