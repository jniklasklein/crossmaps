import unittest

import numpy as np

from collab_memory29 import Memory
from collab_object_retrieval import MAX_ROWS


def patch(part='one', owner='chair', xy=(0, 0), feature=(1, 0, 0), **kwargs):
    pts = np.tile([*xy, 2.], (24,1))
    return dict(local_id=part, entity_id=owner, quality=.8,
                points_camera=pts, dino=feature, **kwargs)


def view(n, *patches, x=0.):
    pose = np.eye(4)
    pose[0, 3] = x
    return dict(id=str(n), robot_id='robot', session_id='trial',
                depth=np.ones((10,20)), K=np.eye(3), T_local_camera=pose,
                global_descriptor=[.12345,.24178], feature_space_id='features',
                geometry_bytes=4300, surfaces=list(patches))


def new():
    return Memory('robot','trial')


class MemoryTests(unittest.TestCase):
    def test_roundtrip_repeated_and_diverse(self):
        source, peer = new(), new()
        packets = []
        for i, feature in enumerate(((1,0,0), (1,0,0), (0,1,0), (0,0,1))):
            f = view(i,patch(feature=feature))
            packet = source.publish(f)
            peer.ingest(packet)
            packets.append(packet)
            a, b = [m.nodes['e:chair'] for m in (source, peer)]
            self.assertEqual(a.count,i+1)
            np.testing.assert_array_equal(a.features,b.features)
            np.testing.assert_allclose(np.linalg.norm(b.features,axis=1),1)
            self.assertEqual(b.views,a.views)
        self.assertEqual(len(packets[2])-len(packets[1]),3)
        self.assertEqual(len(b.features),3)
        self.assertEqual(peer.views['1'].size,4300)
        img = np.asarray(f['global_descriptor'],'<f2').astype('f')
        np.testing.assert_array_equal(peer.views['1'].image,img/np.linalg.norm(img))

    def test_relabel_only_updates_current_revision(self):
        m = new()
        m.publish(view(1, patch(owner=None), patch('two','neighbor')))
        first = m.views['1']
        m.publish(view(2, patch(owner='neighbor'), patch('two','neighbor')))
        self.assertEqual(first.tracks, ('s:one','e:neighbor'))
        self.assertEqual(m.views['1'].tracks, ('e:neighbor',))
        self.assertEqual(set(m.nodes), {'e:neighbor'})
        self.assertEqual(m.nodes['e:neighbor'].count, 2)
        m.publish(view(3,patch(owner='lamp')))
        self.assertEqual(m.nodes['e:lamp'].views, ('1','2','3'))
        self.assertEqual(m.nodes['e:neighbor'].views, ('1','2'))
        self.assertEqual(m.views['2'].tracks, ('e:lamp','e:neighbor'))
        self.assertEqual(m.views['3'].tracks, ('e:lamp',))

    def test_local_motion_and_uncertainty(self):
        static, moved = new(), new()
        for n in range(3):
            static.publish(view(n,patch(xy=(-n,.25)),x=n))
            moved.publish(view(n,patch(xy=(0,.25)),x=n))
        s, t = static.nodes['e:chair'], moved.nodes['e:chair']
        np.testing.assert_allclose(s.xyz,[0,.25,2])
        self.assertLess(s.sigma,t.sigma)
        self.assertGreater(s.stability,t.stability)

    def test_quality_filter_cap_and_missing_features(self):
        m = new()
        m.publish(view(0, patch(feature=None), patch(owner='wall:1'),
                       patch(recognition_only=True), dict(patch(), quality=.1)))
        self.assertFalse(m.nodes)
        m.publish(view(1,*(patch(str(i),None) for i in range(40))))
        self.assertEqual(len(m.nodes),MAX_ROWS)

    def test_recent_statistics_do_not_erase_keyframes(self):
        m = new()
        for n in range(40):
            m.publish(view(n, patch(), patch('two', 'chair') if n<30 else patch('three','cup')))
        node = m.nodes['e:chair']
        self.assertEqual(node.count,40)
        self.assertEqual(node.views[0],'0')
        self.assertEqual(node.views[-1],'39')
        self.assertTrue(all(len(p.samples)<=24 for p in m._parts.values()))

    def test_wrong_session_reordered_duplicate_and_fork(self):
        source, peer, fork = new(), new(), new()
        p = source.publish(view(0,patch()))
        q = source.publish(view(1,patch()))
        fork.publish(view(0))
        for m, packet in [(peer,q), (Memory('robot','other'),p),
                          (Memory('other','trial'),p), (fork,q)]:
            with self.assertRaises(ValueError):
                m.ingest(packet)
        peer.ingest(p)
        with self.assertRaises(ValueError):
            peer.ingest(p)
        peer.ingest(q)

    def test_untrusted_delta_is_atomic(self):
        source, peer = new(), new()
        original = source.publish(view(0,patch()))
        for packet in (original[:-1],original+b'x',b'?',original.replace(b'chair',b'neighbor')):
            with self.assertRaises(ValueError):
                peer.ingest(packet)
            self.assertFalse(peer.nodes)
            self.assertFalse(peer.views)
        peer.ingest(original)
        for invalid in [dict(view(1),feature_space_id='other'), view(0),
                        dict(view(1),global_descriptor=[0,0]),
                        view(1,patch('two',feature=(0,1)))]:
            with self.assertRaises(ValueError):
                source.publish(invalid)
        peer.ingest(source.publish(view(1)))
        self.assertEqual(len(peer.views),2)
