import unittest
from unittest.mock import patch
import numpy as np

from collab_furnishing_aliases import FurnishingAliasCache, furnishing_aliases


def frame(i, offset, *, robot='A', session='s', double=False, rival=False):
    pose=np.eye(4);pose[0,3]=offset
    K=np.array([[200.,0,80],[0,200.,50],[0,0,1.]])
    y,x=np.mgrid[-.06:.061:.015,-.06:.061:.015]
    rgb=np.full((100,160,3),25,np.uint8);depth=np.full((100,160),2.,np.float32)
    surfaces=[]
    for j,shift in enumerate((-.08,.08)):
        pts=np.stack((x.ravel()+shift-offset,y.ravel(),np.ones(x.size)),1).astype(np.float32)
        uv=np.rint(pts[:,:2]*200+[80,50]).astype(int)
        l,t=uv.min(0);r,b=uv.max(0)
        rgb[t:b+1,l:r+1]=[50,170,195];depth[t:b+1,l:r+1]=1.
        local=str(j) if i<2 or j else 'mask:101'
        surfaces.append(dict(local_id='s'+str(j),entity_id=local,quality=.9,points_camera=pts,
                             dino=np.array([1.,0.]),clip=None))
        if j==0 and double:
            surfaces.append(dict(surfaces[-1],local_id='other',entity_id='mask:101'))
            if rival:surfaces.append(dict(surfaces[-1],local_id='third',entity_id='mask:102'))
    return dict(id=f'{robot}-{i}',stamp_ns=i+1,feature_space_id='space',robot_id=robot,session_id=session,
                K=K,depth=depth,rgb=rgb,T_local_camera=pose,surfaces=surfaces)


class FurnishingAliases(unittest.TestCase):
    def test_reunites_disjoint_revisits_without_a_neighbor_or_chain(self):
        fs=[frame(i,x) for i,x in enumerate((-.06,.06,-.046,.075))]
        got=furnishing_aliases(fs)
        self.assertEqual([r['local_ids'] for r in got],[['0','mask:101']])
        self.assertEqual(got[0]['canonical_local_id'],'0')
        self.assertEqual(len(got[0]['witnesses']),4)
        # Exact color and descriptor on both neighbors does not merge them.
        self.assertNotIn('1',got[0]['local_ids'])
        fs[2]['surfaces'][0]['entity_id']='other'
        self.assertEqual(furnishing_aliases(fs),[])

    def test_repeated_views_and_same_place_across_sessions_are_not_aliases(self):
        self.assertEqual(furnishing_aliases([frame(i,0.) for i in range(4)]),[])
        self.assertEqual(furnishing_aliases([frame(i,x,session='q' if i>=2 else 's')
                for i,x in enumerate((-.06,.06,-.046,.075))]),[])
        fs=[frame(i,x,double=True) for i,x in enumerate((-.06,.06))]
        # Moving odometry without visually independent captures is not enough.
        for f in fs:f['_view_thumbnail']=np.zeros((48,64),np.float32)
        self.assertEqual(furnishing_aliases(fs),[])

    def test_one_good_view_competing_track_or_disjoint_coview_vetoes(self):
        self.assertEqual(furnishing_aliases([frame(0,-.06,double=True)]),[])
        self.assertEqual(furnishing_aliases([frame(i,x,double=True,rival=True)
            for i,x in enumerate((-.06,.06))]),[])
        fs=[frame(i,x,double=True) for i,x in enumerate((-.06,.06))]
        self.assertEqual(len(furnishing_aliases(fs)),1)
        bad=frame(4,-.03)
        bad['surfaces'][0]['entity_id']='0'
        bad['surfaces'][1]['entity_id']='mask:101'
        self.assertEqual(furnishing_aliases(fs+[bad]),[])

    def test_disposable_cache_honors_pose_corrections_and_eviction(self):
        fs=[frame(i,x,double=True) for i,x in enumerate((-.06,.06))]
        c=FurnishingAliasCache()
        expected=furnishing_aliases(fs,c)
        with patch('collab_furnishing_aliases._frame_measurements',side_effect=AssertionError), \
             patch('collab_furnishing_aliases._witnesses',side_effect=AssertionError):
            self.assertEqual(expected,furnishing_aliases(fs,c))
        fs[1]['T_local_camera'][0,3]=.8
        self.assertEqual(furnishing_aliases(fs,c),[])
        self.assertEqual(furnishing_aliases([],c),[])
        self.assertFalse(c.frames);self.assertFalse(c.pairs)

    def test_repeated_support_after_twelve_observations_does_not_revoke_pair(self):
        base=[frame(i,x,double=True) for i,x in enumerate((-.06,.06))]
        cache=FurnishingAliasCache()
        expected=furnishing_aliases(base,cache)
        self.assertEqual(len(expected),1)
        # The two formerly accepted views stay in the bank. Extra DDs from a
        # stationary camera neither add corroboration nor retract existing proof.
        repeated=[dict(base[-1],id=f'later-{i}',stamp_ns=10+i) for i in range(16)]
        self.assertEqual(furnishing_aliases(base+repeated,cache),expected)
        # Scene-wide capture growth unrelated to these objects cannot split them.
        filler=[dict(base[0],id=f'empty-{i}',stamp_ns=40+i,surfaces=[]) for i in range(250)]
        self.assertEqual(furnishing_aliases(base+repeated+filler,cache),expected)
        # A contradictory 19th view is NOT hidden by the positive witness cap.
        bad=dict(base[0],id='split',stamp_ns=300,
                 surfaces=[base[0]['surfaces'][0],dict(base[0]['surfaces'][-1],entity_id='mask:101')])
        self.assertEqual(furnishing_aliases(base+repeated+[bad],cache),[])
        changed=dict(base[0],id='unlike',stamp_ns=301,surfaces=[
            dict(base[0]['surfaces'][0],dino=np.array([-1.,0.]))])
        self.assertEqual(furnishing_aliases(base+repeated+[changed],cache),[])
        self.assertEqual(furnishing_aliases(base+repeated,cache),expected)

    def test_first_late_independent_view_can_qualify_after_long_parked_prefix(self):
        st=frame(0,-.06,double=True)
        parked=[dict(st,id=f'id-{i}',stamp_ns=i+1) for i in range(20)]
        self.assertEqual(furnishing_aliases(parked),[])
        moved=dict(frame(1,.06,double=True),id='new-view',stamp_ns=22)
        self.assertEqual(len(furnishing_aliases(parked+[moved])),1)
