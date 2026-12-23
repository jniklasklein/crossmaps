"""Exercise measured contact, history independence and the packet boundary."""
import json
import unittest

import numpy as np

import collab_consolidation32 as con
from collab_scene_pipeline import pack, unpack
from collab_correspondence31 import query


def fixture():
    return dict(rgb=np.full((104, 144, 3), [45, 28, 153], np.uint8),
                depth=np.ones((104, 144), np.float32), K=np.array(
                    [[200., 0, 68], [0, 200., 52], [0, 0, 1]]),
                T_local_camera=np.eye(4), surfaces=[])


def add(frame, key, start, *, descriptor=(1., 0.), owner=None):
    v, u = np.mgrid[24:81:4, start:start+40:4].reshape(2, -1)
    xyz = np.column_stack(((u-68)/200, (v-52)/200, np.ones(len(u))))
    xyz *= frame['depth'][v, u, None]
    frame['surfaces'].append(dict(local_id=key, entity_id=owner or key,
        quality=.95, dino=np.array(descriptor), points_camera=xyz))


class Consolidation(unittest.TestCase):
    def test_duplicates_reverse_and_remain_bounded(self):
        f = fixture()
        add(f,'a',20)
        add(f,'b',20)
        add(f,'aux',20,owner='mask:aux')
        tree = json.loads(json.dumps(con.analyze(f)))
        self.assertEqual(len(set(tree['owners']['D'].values())), 1)
        self.assertEqual(len(tree['links']), 2)
        self.assertEqual(len(set(query(f).objects.owners)), 2)
        temp = con.apply(f,tree,'D')
        self.assertEqual(len(set(query(temp).objects.owners)), 1)
        self.assertEqual(temp['surfaces'][2]['entity_id'],'mask:aux')
        for s, t in zip(f['surfaces'],temp['surfaces']):
            self.assertIs(s['points_camera'],t['points_camera'])
        self.assertEqual(tree['owners']['J'],dict(a='a', b='b', aux='mask:aux'))
        self.assertEqual(len(unpack(*pack(temp))['surfaces']), 2)
        self.assertEqual(len({s['entity_id'] for s in unpack(*pack(temp))['surfaces']}), 1)
        self.assertEqual(con.analyze(dict(f,surfaces=f['surfaces'][::-1])),tree)

    def test_seam_requires_depth_not_just_aligned_planes(self):
        f = fixture()
        add(f,'a',20)
        add(f,'b',60)
        tree = con.analyze(f)
        self.assertEqual(len(set(tree['owners']['D'].values())),2)
        self.assertEqual(len(set(tree['owners']['F'].values())),1)
        self.assertEqual(tree['links'][0]['kind'],'plane')
        for depth in (np.nan, 2., .7):
            f['depth'][:,58] = depth
            self.assertEqual(con.analyze(f)['links'], [])

    def test_same_colour_is_not_enough(self):
        f = fixture()
        add(f,'a',20)
        add(f,'b',60,descriptor=(0.,1.))
        self.assertEqual(con.analyze(f)['links'], [])
        f['surfaces'][1]['dino']=None
        self.assertEqual(con.analyze(f)['links'], [])
        f['surfaces'][1]['dino']=np.array([1.,0.])
        f['rgb'][:,60:]=[155,45,20]
        self.assertEqual(con.analyze(f)['links'], [])

    def test_corner_needs_object_stage(self):
        f = fixture()
        f['depth'][:,60:] = 1/(1-np.arange(84)/200)
        add(f,'a',20)
        add(f,'b',60)
        tree = con.analyze(f)
        self.assertEqual(len(set(tree['owners']['F'].values())),2)
        self.assertEqual(len(set(tree['owners']['O'].values())),1)
        self.assertEqual(tree['links'][0]['kind'],'object')
        f['surfaces'][0]['entity_id']='different'
        with self.assertRaises(ValueError):
            con.apply(f,tree,'O')

    def test_do_not_bridge_neighboring_objects_or_untouched_tracks(self):
        f = fixture()
        add(f,'a',20)
        add(f,'b',84)
        add(f,'mask',20,owner='mask:aux')
        add(f,'wall',20,owner='wall:1')
        add(f,'tiny',20)
        tiny = f['surfaces'][-1]
        tiny.update(entity_id=None, points_camera=tiny['points_camera'][:4])
        tree = con.analyze(f)
        owners = tree['owners']['O']
        self.assertNotEqual(owners['a'],owners['b'])
        self.assertEqual(owners['wall'],'wall:1')
        self.assertIsNone(owners['tiny'])
        self.assertEqual(owners['mask'],owners['a'])
        self.assertEqual(con.analyze(fixture())['links'],[])
