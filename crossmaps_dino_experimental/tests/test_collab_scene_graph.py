"""The scene graph is a view, not another identity or ground-truth store."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from collab_backend import identifier
from collab_furnishing_aliases import _incumbent
from collab_scene_graph import attach_scene_geometry, build_scene_graph, source_member
from collab_shared_ids import effective_shared_roster, shared_camera_ids

SESSIONS = {'a':'s1','b':'s2'}
def cap(robot, i, *owners):
    return dict(id=robot+str(i), stamp_ns=i, robot_id=robot, session_id=SESSIONS[robot],
                surfaces=[dict(entity_id=o,points_camera=np.array([[0,0,1],[.1,0,1],[0,.1,1]])) for o in owners])

def member(r, e):
    return source_member(r, SESSIONS[r], e)

def globalid(m):
    return identifier('global_entity', m['id'])

def group(a, b):
    return dict(id=globalid(a), members=[a,b], aligned=True, confidence='cross_source_linked_hypothesis')

def proof(r, a, b):
    return dict(robot_id=r, session_id=SESSIONS[r], local_ids=[a,b], canonical_local_id=a,
                witnesses=[r+'1',r+'2'])

def make_snapshot(groups, rows=(), rejected=()):
    links = [dict(state='accepted',active=True,alignment_valid=True,compatible_current=True,
                  members=[m['id'] for m in g['members']]) for g in groups]
    return dict(robots=[dict(robot_id=r,session_id=s,aligned=True,alignment_state='confirmed') for r,s in SESSIONS.items()],
                shadow_mode=False,global_entities=groups,entity_links=links,scene_local_equivalences=rows,
                scene_excluded_links=rejected)

def test_capture_not_map_proximity_and_raw_observations_only():
    one = cap('a', 1, '1','2','2',None,'invalid')
    one['surfaces'][-1]['points_camera'] = np.array([[0,0,0],[0,0,-1],[0,0,np.nan]])
    two, three = cap('a', 2, '1','2'), cap('b', 1, '1')
    stale = dict(cap('b', 0, 'should-not-appear'), session_id='old')
    graph = build_scene_graph([two, one, dict(one,id='duplicate'), three, stale], SESSIONS, [])
    assert graph['coverage']['retained_captures'] == 3
    assert len(graph['nodes'])==3 and not graph['coverage']['shared_nodes']
    edge, = graph['edges']
    assert edge['type']=='co_observed' and edge['witnesses']==['a1','a2'] and edge['robots']==['a']
    assert {edge['source'],edge['target']} == {globalid(member('a',k)) for k in ('1','2')}
    assert not build_scene_graph([one, dict(one,id='again')],SESSIONS,[])['edges']
    json.dumps(graph, allow_nan=False)

def test_source_repair_join_unlink_preserves_immutable_handles_and_session_isolation():
    a,b,u=member('a','crate'),member('b','box'),member('a','again')
    g=group(a,b)
    frames=[cap('a',1,'crate'),cap('a',2,'again'),cap('b',1,'box')]
    rows=[proof('a','crate','again')]
    result=build_scene_graph(frames,SESSIONS,[g],local_equivalences=rows)
    node,=result['nodes']
    assert node['id']==g['id'] and node['scope']=='shared' and node['capture_count']==3
    ms={m['id']:m for m in node['members']}
    assert set(ms)=={a['id'],b['id'],u['id']} and not ms[u['id']]['native_shared']
    assert ms[u['id']]['source_node_id']==a['id']
    undone=build_scene_graph(frames,SESSIONS,[],local_equivalences=rows)
    assert {n['scope'] for n in undone['nodes']}=={'local'}
    assert {n['id'] for n in undone['nodes']}=={globalid(a),globalid(b)}
    assert len(build_scene_graph(frames,SESSIONS,[])['nodes'])==3
    snap=make_snapshot([g],rows)
    assert shared_camera_ids(snap,'a','s1',SESSIONS)=={'crate':g['id'],'again':g['id']}
    assert shared_camera_ids(snap,'a','s1',dict(SESSIONS,b='new'))=={}
    snap['entity_links'][0]['compatible_current']=False
    assert not effective_shared_roster(snap,SESSIONS)

def test_distinct_confirmed_peers_and_operator_veto_are_not_bridged():
    a,x,b,y = member('a','pot'),member('a','other'),member('b','pot'),member('b','other')
    first,second=group(a,b),group(x,y)
    frames=[cap(r,i,'pot','other') for r in SESSIONS for i in (1,2)]
    rows=[proof('a','pot','other')]
    g=build_scene_graph(frames,SESSIONS,[first,second],local_equivalences=rows)
    assert not g['local_equivalences'] and len(g['nodes'])==2
    assert g['pending_equivalences'][0]['reason']=='competing_shared_ids'
    rows.append(proof('b','pot','other'))
    veto={identifier('entity_link', *sorted((x['id'],y['id'])))}
    g=build_scene_graph(frames,SESSIONS,[first],local_equivalences=rows,blocked_links=veto)
    assert len(g['nodes'])==3 and not g['local_equivalences']
    snap=make_snapshot([first],rows,veto)
    assert shared_camera_ids(snap,'a','s1',SESSIONS)=={'pot':first['id']}
    assert shared_camera_ids(snap,'b','s2',SESSIONS)=={'pot':first['id']}
    snap.update(scene_excluded_links=[],shadow_mode=True)
    assert shared_camera_ids(snap,'b','s2',SESSIONS)=={'pot':first['id']}

def test_no_transitive_identity_from_local_chain():
    frames=[cap('a',i,'x','y','z') for i in (1,2)]
    g=build_scene_graph(frames,SESSIONS,[],local_equivalences=[proof('a','x','y'),proof('a','y','z')])
    assert len(g['nodes'])==3 and not g['local_equivalences']
    assert g['pending_equivalences'][0]['reason']=='incomplete_pairwise_evidence'

def test_shadow_mode_can_repair_local_nodes_but_cannot_enlarge_a_confirmed_peer_group():
    frames=[cap('a',1,'crate','crateB','pot','potB'),cap('a',2,'crateB','potB'),cap('b',1,'box')]
    rows=[proof('a','crate','crateB'),proof('a','pot','potB')]
    g=build_scene_graph(frames,SESSIONS,[group(member('a','crate'),member('b','box'))],
                        local_equivalences=rows,extend_shared=False)
    assert len(g['nodes'])==3 and g['local_equivalences']==rows[1:]
    assert [r['reason'] for r in g['pending_equivalences']]==['automatic_sharing_off']

def test_unretained_or_foreign_source_witness_does_not_resolve_local_name():
    frames=[cap('a',1,'x','y'),cap('b',2,'x','y')]
    row=proof('a','x','y')
    for refs in (['a1','missing'],['a1','b2'],['a1','a1']):
        graph=build_scene_graph(frames,SESSIONS,[],local_equivalences=[dict(row,witnesses=refs)])
        assert len(graph['nodes'])==4 and not graph['local_equivalences']

def test_coincident_births_prefer_visible_incumbent_and_ignore_future_votes():
    stamps={str(i):i for i in range(7)}
    seen={'a':{'0','2'},'z':{'0','1','2'}}
    assert _incumbent('a','z',seen,stamps)=='z'
    seen['a'].update(('3','4','5','6'))
    assert _incumbent('a','z',seen,stamps)=='z'
    assert _incumbent('a','z',{'a':{'0','1'},'z':{'0','1','2','3'}},stamps)=='a'

def test_witness_cap_keeps_first_and_last_sightings_and_late_arriving_peer():
    groups=[group(member('a',v),member('b',v)) for v in ('1','2')]
    frames=[cap('a',i,'1','2') for i in range(15)]+[cap('b',i,'1','2') for i in range(20,40)]
    graph=build_scene_graph(frames,SESSIONS,groups)
    edge,=graph['edges']
    for row in [edge,*graph['nodes']]:
        assert row['capture_count']==35 and len(row['witnesses'])==8
        assert {'a0','a14','b20','b39'}<=set(row['witnesses'])

def test_metric_extent_is_observed_and_world_coordinates_require_a_confirmed_capture_pose():
    a1,a2,b=cap('a',1,'obj'),cap('a',2,'obj'),cap('b',1,'obj')
    for f,count,x in ((a1,30,0),(a2,3,2),(b,3,0)):
        f['T_local_camera']=np.eye(4)
        f['T_local_camera'][0,3]=x
        f['surfaces'][0]['points_camera']=np.tile([0.,0.,1.],(count,1))
    graph=build_scene_graph([a1,a2,b],SESSIONS,[])
    attach_scene_geometry(graph,[a1,a2,b],{'a1':np.eye(4)})
    a_node=next(n for n in graph['nodes'] if n['members'][0]['robot_id']=='a')
    by_space={g['frame']:g for g in a_node['measured_geometry']}
    assert by_space['local']['mean_observed_center']==[1.,0.,1.]  # 1 vote per capture
    assert by_space['local']['measured_max']==[2.,0.,1.] and by_space['local']['units']=='m'
    assert by_space['confirmed_world']['captures']==1
    b_node=next(n for n in graph['nodes'] if n['members'][0]['robot_id']=='b')
    assert [g['frame'] for g in b_node['measured_geometry']]==['local']
    assert all(isinstance(c['stamp_ns'],str) for c in graph['captures'])
