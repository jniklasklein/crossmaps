import copy
import unittest

import numpy as np
from collab_part_links import part_links


def patch(x=0.):
    return np.array([(x+i*.033,j*.033,1+.002*i*j) for i in range(7) for j in range(6)],np.float32)


def sequence(robot,parts):
    frames=[]; poses={}
    for idx in range(2):
        fid=f'{robot}{idx}'
        cam=np.eye(4); cam[0,3]=idx*.18+(.21 if robot=='B' else 0.)
        surfaces=[dict(local_id=sid,entity_id=eid,points_camera=xyz-cam[:3,3],quality=.85,
                       dino=np.asarray(dino,dtype=np.float32),clip=np.array([1.,0.]))
                  for sid,eid,xyz,dino in parts]
        frames.append(dict(id=fid,robot_id=robot,session_id='s'+robot,feature_space_id='space',
                           seq=idx,stamp_ns=10**9*(idx+1),_view_thumbnail=np.array([float(idx)]),
                           T_local_camera=cam.copy(),surfaces=surfaces))
        poses[fid]=cam.copy()
    return frames,poses


class PartLinkTests(unittest.TestCase):
    def test_shared_part_without_averaging_the_nonoverlapping_complement(self):
        left,lp=sequence('A',[('1','a',patch(),[1,0]),('2','a',patch(-.65),[0,1])])
        right,rp=sequence('B',[('3','b',patch(),[1,0]),('4','b',patch(.65),[0,-1])])
        before=copy.deepcopy(left+right)
        rows=part_links(left+right,{**lp,**rp})
        self.assertEqual(len(rows),1); self.assertTrue(rows[0]['active'])
        self.assertTrue(all(set(w['local_ids'])=={'1','3'} for w in rows[0]['witness_parts']))
        self.assertEqual({w['frames'][0][0] for w in rows[0]['witness_parts']},
                         {rows[0]['witness_parts'][0]['frames'][0][0]})
        for f,g in zip(left+right,before):
            for a,b in zip(f['surfaces'],g['surfaces']):
                np.testing.assert_array_equal(a['points_camera'],b['points_camera'])
                self.assertEqual((a['local_id'],a['entity_id']),(b['local_id'],b['entity_id']))

    def test_competing_neighbors_cannot_both_get_a_shared_parent(self):
        a,pa=sequence('A',[('1','a',patch(),[1,0])])
        b,pb=sequence('B',[('5','b',patch(),[1,0]),('6','c',patch(.003),[1,0])])
        links=part_links(a+b,{**pa,**pb})
        self.assertEqual(len(links),2)
        self.assertTrue(all(not e['active'] and e['reason']=='competing_parent' for e in links))
        # Same appearance but just side-by-side or distant are not overlapping parts.
        for dx in (.23, .9):
            b,pb=sequence('B',[('6','c',patch(dx),[1,0])])
            self.assertEqual(part_links(a+b,{**pa,**pb}),[])

    def test_stationary_repeats_incompatible_features_and_unaligned_frames(self):
        a,pa=sequence('A',[('1','a',patch(),[1,0])])
        b,pb=sequence('B',[('2','b',patch(),[1,0])])
        for f in b:
            f['_view_thumbnail'][:]=0.
        links=part_links(a+b,{**pa,**pb})
        self.assertEqual(len(links),1); self.assertFalse(links[0]['active'])
        self.assertEqual(part_links(a+b,pa),[])
        for f in b: f['feature_space_id']='wrong'
        self.assertEqual(part_links(a+b,{**pa,**pb}),[])

    def test_uncorroborated_part_has_only_its_measured_surfaces(self):
        a,pa=sequence('A',[('1','a',patch(),[1,0]),('2','a',patch(.6),[1,0])])
        b,pb=sequence('B',[('2',None,patch(),[1,0])])
        self.assertFalse(part_links(a+b,{**pa,**pb}))
        out=part_links(a+b,{**pa,**pb},{('B0','2'):'b'})
        self.assertEqual(len(out),1)
        self.assertFalse(out[0]['active'])
        self.assertTrue(all(set(row['local_ids'])=={'1','2'} for row in out[0]['witness_parts']))

    def test_two_independently_seen_distinct_parts_can_support_one_parent(self):
        a,pa=sequence('A',[('left','a',patch(),[1,0]),('right','a',patch(.35),[0,1])])
        b,pb=sequence('B',[('9','b',patch(),[1,0]),('8','b',patch(.35),[0,1])])
        # No capture on either rover sees the entire object.
        for seq in (a,b):
            seq[0]['surfaces']=seq[0]['surfaces'][:1]
            seq[1]['surfaces']=seq[1]['surfaces'][1:]
        row,=part_links(a+b,{**pa,**pb})
        self.assertTrue(row['active'])
        self.assertEqual({frozenset(w['local_ids']) for w in row['witness_parts']},
                         {frozenset(['left','9']),frozenset(['right','8'])})
