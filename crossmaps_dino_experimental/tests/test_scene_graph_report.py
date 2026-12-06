"""An old or unrelated experiment may never populate this run's dashboard."""
import hashlib
import json

from collab_entity_report import scene_graph_score


def test_scene_metrics_check_sample_provenance_and_denominators(tmp_path):
    run='20261130-090000-1234'
    folder=tmp_path/run
    folder.mkdir()
    original=b'owned-cutoff'
    digest=hashlib.sha256(original).hexdigest()
    (folder/'probe-estimator-cutoff.json').write_bytes(original)
    (folder/'probe-keyframe-truth.json').write_text(json.dumps(dict(
        run_id=run,estimator_cutoff_sha256=digest,retained=2,associated=2,frames={'f':{},'g':{}})))
    shared=dict(confirmed_same_id_view_pairs=2,eligible_same_instance_cross_source_view_pairs=6,correct_view_pairs=1)
    local=dict.fromkeys(('rover_a','rover_b'),dict(reacquired_disjoint_ids=1,reacquired_transitions=2,
        views_with_multiple_ids=3,named_owned_views=4))
    graph=dict(confirmed_distinct_instances=1,jointly_visible_instances=2,co_observed=dict(
        distinct_true_pairs_recovered=2,eligible_truth_pairs=3,contradicted_edges=1,insufficient_evidence_edges=2,emitted_edges=4))
    actual=dict(opportunities=2,shared_before=1,same_id_retained=0,switched_id=1,lost_shared=0,new_shared=1,shared_neither=0)
    sample=dict(schema=1,kind='ground_truth_scene_graph_evaluation',run_id=run,retained_captures=2,cutoff_sha256=digest,
        local_at_capture=local,shared_at_capture=shared,actual_scene_shared_at_capture=None,
        prefix_replay=dict(local=local,shared=shared),terminal_scene_graph=graph,terminal_repaired_scene_graph=graph,
        atrium_revisit=dict(eligible_both=2,shared_retention=dict(actual_scene_graph=actual)))
    path=folder/'scene-graph-evaluation.json'
    write=lambda: path.write_text(json.dumps(sample))
    write()
    out=scene_graph_score(run,2,tmp_path)
    assert out['native_local']==[2,4,6,8] and out['native_shared']==[1,6,1]
    assert out['recorded_shared'] is None and out['revisit']['recorded']['kept']==0
    revisit=sample['atrium_revisit']
    revisit['targets']={'tile_atrium/potting_crate':dict(by_source=dict(
        rover_a=dict(qualified=True,raw_local=dict(named_before=True,named_after=True,id_retained=True)),
        rover_b=dict(qualified=False)),shared_retention=dict(actual_scene_graph=None))}
    write()
    assert scene_graph_score(run,2,tmp_path)['revisit']['targets']==[
        dict(name='Potting crate',a='retained',b='gap_not_scored',shared='unscored')]
    assert scene_graph_score(run,1,tmp_path) is None
    actual['same_id_retained']=1
    write()
    assert scene_graph_score(run,2,tmp_path) is None
    actual['same_id_retained']=0
    write()
    (folder/'probe-estimator-cutoff.json').write_bytes(b'another-cutoff')
    assert scene_graph_score(run,2,tmp_path) is None
