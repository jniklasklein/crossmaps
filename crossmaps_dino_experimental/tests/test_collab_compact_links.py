"""End-to-end certificates; exact measured fixtures, no simulator labels."""
from types import SimpleNamespace
import unittest

import numpy as np

from collab_compact_links import compact_certificates


def make_scene(colors=((30, 100, 165), (165, 55, 20)), offsets=(-.08, .08),
               alternate=None, moving=True):
    """Adjacent flat faces, whose camera poses and rendered RGB-D agree."""
    k = np.array([[160., 0., 80.], [0., 160., 50.], [0., 0., 1.]])
    a = np.linspace(-.055, .055, 8)
    x, y = np.meshgrid(a, a)
    patches = [np.stack((x.ravel() + shift, y.ravel(), np.ones(x.size)), axis=1).astype(np.float32)
               for shift in offsets]
    b = SimpleNamespace(robots={'A':'A:s', 'B':'B:s'}, submaps={'map':{
        'T_world_submap': np.eye(4), 'aligned': True}}, keyframes={},
        _distinct_views=lambda l,r: np.linalg.norm(l['T_submap_camera'][:3,3]-r['T_submap_camera'][:3,3])>.1)
    entities = {}
    for robot in ('A','B'):
        for n in range(2):
            fid = f'{robot}:{n}'
            pose = np.eye(4); pose[0,3] = (.13*n if moving else 0) + (.015 if robot=='B' else 0)
            # Render near, filled face interiors against a distinctly deeper wall.
            z = np.full((100,160), 2.5, np.float32); rgb = np.full((100,160,3), 80, np.uint8)
            ss = []
            for i, world in enumerate(patches):
                pts = (world-pose[:3,3]).astype(np.float32)
                uv = np.rint(pts[:,:2]*160+[80,50]).astype(int)
                l,t = uv.min(axis=0); r,v = uv.max(axis=0)
                z[t:v+1,l:r+1] = 1.; rgb[t:v+1,l:r+1] = (alternate or colors)[i] if robot=='B' else colors[i]
                eid = 'mask:part:'+str(i) if robot=='A' else 'E'+str(i)
                ss.append(dict(local_id='seg'+str(i),entity_id=eid,quality=1.,points_camera=pts,
                               dino=np.array([1.,0.]),clip=None))
                entities.setdefault(f'{robot}/'+eid,dict(local_id=eid,robot_id=robot,session_id='s',
                                    frames=[],feature_space_id='real-dino',points=world))['frames'].append(fid)
            b.keyframes[fid] = dict(rgb=rgb,depth=z,K=k,id=fid,stamp_ns=n+1,robot_id=robot,
                                     source_id=robot+':s',submap_id='map',surfaces=ss,T_submap_camera=pose)
    return b, entities


class CompactLinks(unittest.TestCase):
    def test_both_neighbors_link_separately(self):
        backend, owners = make_scene()
        links = compact_certificates(backend, owners, set())
        self.assertEqual({tuple(w['members']) for w in links},
                         {('A/mask:part:0','B/E0'),('A/mask:part:1','B/E1')})
        for w in links:
            self.assertEqual(len(w['witnesses']),4)
            self.assertEqual(set(w['witness_surfaces']),set(w['members']))

    def test_veto_stationary_bad_color_or_exhausted_budget(self):
        backend, owners = make_scene(moving=False)
        self.assertEqual(compact_certificates(backend,owners,set()),[])
        backend, owners = make_scene(alternate=((179,25,56),(22,155,190)))
        self.assertEqual(compact_certificates(backend,owners,set()),[])
        backend, owners = make_scene()
        self.assertEqual(compact_certificates(backend,owners,set(),pair_budget=3),[])
        with self.assertRaises(ValueError):
            compact_certificates(backend,owners,set(),pair_budget=999999)

    def test_occupied_geometry_on_either_side_prevents_duplicate(self):
        backend, owners = make_scene()
        # Existing canonical ID occupies A's physical patch, under a different source-local UID.
        owners['A/E99'] = dict(owners['A/mask:part:0'], local_id='E99')
        links = compact_certificates(backend,owners,{'A/E99'})
        self.assertEqual([w['members'] for w in links],[['A/mask:part:1','B/E1']])

    def test_equivalent_simultaneous_rivals_do_not_become_a_winner(self):
        backend, owners = make_scene()
        owners['B/rival'] = dict(owners['B/E0'],local_id='R')
        for f in backend.keyframes.values():
            if f['robot_id']=='B':
                f['surfaces'].append(dict(f['surfaces'][0],local_id='other',entity_id='R'))
        wins=compact_certificates(backend,owners,set())
        self.assertEqual([w['members'] for w in wins],[['A/mask:part:1','B/E1']])
