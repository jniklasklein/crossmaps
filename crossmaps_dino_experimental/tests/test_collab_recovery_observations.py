from types import SimpleNamespace

import numpy as np

from collab_recovery_observations import RecoveryObservations


def test_published_object_graph_is_measured_bounded_and_revisable():
    graph=RecoveryObservations()
    a='object:local:1';b='object:local:2';labels=(a,b,'numeric-source')
    state=SimpleNamespace(tracks={1:SimpleNamespace(name=a,views=[1,2]),2:SimpleNamespace(name=b,views=[1,2])})
    raw=np.array([[-1,-1,3],[-1,-2,3]],np.int32)
    z=np.full(raw.shape,2.,np.float32)
    out=raw.copy();out[0,:2]=1;out[1,0]=3;out[1,1]=2
    pose=np.eye(4);pose[0,3]=3.;K=np.eye(3)
    def get(n, pred):
        return graph.update('A','s1',n,state,raw,pred,labels,z,K,pose,1)['nodes']
    first,=get(1,out)
    assert first['source_key']==['A','s1',a]
    assert first['support_centroid_local_m']==[4.,0.,2.]
    assert first['measured_grid_sites']==2 and first['measured_capture_count']==1
    assert first['observed_now'] and first['independent_track_views']==2
    stale,=get(2,raw)
    assert not stale['observed_now'] and stale['last_observed_stamp_ns']==1
    again,=get(3,out);assert again['first_observed_stamp_ns']==1 and again['measured_capture_count']==2
    state.tracks.clear()
    assert get(4,raw)==[] # two free-space confirmations / TTL retire the upstream track
