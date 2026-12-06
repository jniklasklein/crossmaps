import numpy as np
from collab_map_text_query import score_map_query,POINT_BUDGET


def frame(robot,fid,surfaces):
    return dict(id=fid,robot_id=robot,session_id='s'+robot,surfaces=[
        dict(entity_id=lid,clip=v,points_camera=np.tile([0.,0.,1.],(4,1))) for lid,v in surfaces])


def test_only_confirmed_coordinates_and_bound_vectors_no_query_identity_feedback():
    a=frame('a','A',[(None,[1.,0.]),('7',[0.,1.]),('9',[1.]),('bad',[float('nan'),1.])])
    b=frame('b','B',[('7',[1.,0.])])
    w=np.eye(4);w[0,3]=2
    data=score_map_query([a,b],{'A':w},{},[1.,0.],'heatmap')
    assert len(data['points'])==8 and {tuple(p[:3]) for p in data['points']}=={(2.,0.,1.)}
    assert {p[3] for p in data['points']}=={0.,1.}
    e=score_map_query([a,b],{'A':w,'B':w},{},[1.,0.],'entities')['entities']
    assert len(e)==2 and all(r['shared_id'] is None for r in e)
    assert e[0]['members'][0]['robot_id']=='b' and e[0]['rank']==1


def test_map_entity_votes_balance_robots_captures_and_fragment_counts():
    frames=[frame('a',str(i),[('1',[1.,0.])]*4) for i in range(8)]+[frame('b','B',[('2',[0.,1.])])]
    score=score_map_query(frames,{f['id']:np.eye(4) for f in frames},
        {'a':{'1':'joint'},'b':{'2':'joint'}},[1.,0.],'entities')
    ent,=score['entities']
    assert ent['shared_id']=='joint' and ent['captures']==9 and ent['score']==.5
    assert len(score['points'])<=POINT_BUDGET and all(row[3]==.5 for row in score['points'])
