import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import numpy as np

from collab_floor_tracks import SourceFloorTracks,floor_certificates,recorded_floor_overlay
from collab_backend import Backend, identifier
from collab_shared_projection import projection_from_keyframe,add_mask_tracks,_label_styles,_OVERFLOW


def frame(robot,i,dx=0.,color=110):
    h,w=180,320;k=np.array([[225.,0,159.5],[0,225.,89.5],[0,0,1.]])
    # Ground-plane equation in optical frame: y=+0.22. Vertical wall beyond 4 m.
    y=np.arange(h)[:,None];d=np.broadcast_to(np.minimum(4.,.22*k[1,1]/np.maximum(.01,y-k[1,2])),(h,w)).astype(np.float32).copy()
    p=np.eye(4);p[:3,:3]=[[0,0,1],[-1,0,0],[0,-1,0]];p[2,3]=.22
    mount=np.linalg.inv(p);p[0,3]=dx
    return dict(robot_id=robot,id=robot+str(i),session_id=robot,source_id=robot,seq=i,
                submap_id=robot,stamp_ns=i*10**9,rgb=np.full((h,w,3),color,np.uint8),
                depth=d,K=k,surfaces=[],T_submap_camera=p,T_local_camera=p,T_camera_base=mount,
                pose_quality={'capture_chain':{'base_frame':'base_footprint'}})


def observe(t,f):
    s,over=t.observe(depth=f['depth'],K=f['K'],T_local_camera=f['T_local_camera'],stamp_ns=f['stamp_ns'],
                     T_camera_base=f['T_camera_base'],base_frame='base_footprint')
    f['surfaces']=s
    return over


def model(separation=0.,color_b=110,stationary=False):
    entities={};fs={};sources={r:dict(aligned=True,T_world_submap=np.eye(4)) for r in ('a','b')}
    for r in sources:
        t=SourceFloorTracks()
        for i in (1,2,3):
            f=frame(r,i,0 if stationary else .15*i,110 if r=='a' else color_b)
            observe(t,f);fs[f['id']]=f
        entities[r]=dict(robot_id=r,session_id=r,local_id='floor:1')
    sources['b']['T_world_submap'][0,3]=separation
    return SimpleNamespace(robots={'a':'a','b':'b'},sessions={r:{'session_id':r} for r in sources},
               keyframes=fs,submaps=sources,_distinct_views=lambda a,b:
               abs(a['T_local_camera'][0,3]-b['T_local_camera'][0,3])>.1),entities


class FloorOwnership(unittest.TestCase):
    def test_source_uses_calibrated_ground_not_tabletop_or_wall(self):
        f=frame('a',1);t=SourceFloorTracks()
        f['depth'][115:150,145:192]=.5
        over=observe(t,f)
        self.assertEqual(len(over),1)
        self.assertFalse(over[0][1][128,161]);self.assertTrue(over[0][1][160,210])
        self.assertIsNotNone(recorded_floor_overlay(f))
        f['depth'][:]=.75
        self.assertIsNone(recorded_floor_overlay(f))
        f['stamp_ns']+=100
        self.assertFalse(observe(t,f))
        f=frame('x',5)
        for mount,base in ((None,'base_footprint'),(f['T_camera_base'],'base_link')):
            self.assertEqual(t.observe(depth=f['depth'],K=f['K'],T_local_camera=f['T_local_camera'],
                             T_camera_base=mount,base_frame=base,stamp_ns=f['stamp_ns']),([],[]))

    def test_source_disjoint_islands_are_not_same_by_height(self):
        t=SourceFloorTracks()
        ids=[observe(t,frame('a',i+1,x))[0][0] for i,x in enumerate((0,.10,16,16.1,0))]
        self.assertEqual(ids,['floor:1','floor:1','floor:2','floor:2','floor:1'])

    def test_shared_promotion_only_with_overlap_confirmed_geometry_and_two_views(self):
        b,e=model()
        self.assertEqual(len(floor_certificates(b,e)),1)
        b.submaps['b']['aligned']=False
        self.assertFalse(floor_certificates(b,e))
        for case in (dict(separation=12.),dict(stationary=True),dict(color_b=230)):
            self.assertFalse(floor_certificates(*model(**case)))
        b,e=model()
        b.submaps['b']['T_world_submap'][2,3]=.16
        self.assertFalse(floor_certificates(b,e))

    def test_existing_pure_native_floor_link_is_not_duplicated(self):
        b,e=model()
        for f in b.keyframes.values():
            f['surfaces'].append(dict(f['surfaces'][0],local_id='legacy-part',entity_id='3'))
            e['native'+f['robot_id']]=dict(robot_id=f['robot_id'],session_id=f['session_id'],local_id='3')
        self.assertFalse(floor_certificates(b,e,primary_members=[('nativea','nativeb')]))

    def test_ambiguous_views_are_measurements_not_whole_floor_links(self):
        b,e=model()
        e['b2']=dict(robot_id='b',session_id='b',local_id='floor:2')
        for f in b.keyframes.values():
            if f['robot_id']=='b':
                f['surfaces'].append(dict(f['surfaces'][0],local_id='floorseg:2',entity_id='floor:2'))
        patches=[]
        self.assertEqual(floor_certificates(b,e,overlap_sink=patches.append),[])
        self.assertEqual({tuple(sorted(p['members'])) for p in patches},{('a','b'),('a','b2')})
        for p in patches:
            self.assertEqual(len(p['capture_examples']),2)
            first,second=(w['frames'] for w in p['capture_examples'])
            self.assertTrue(all(a!=b for a,b in zip(first,second)))
        b.submaps['b']['aligned']=False
        patches=[];self.assertEqual(floor_certificates(b,e,overlap_sink=patches.append),[])
        self.assertFalse(patches)

    def test_current_patch_audit_obeys_withdrawal_exclusion_replay_and_rollover(self):
        # Keep real captured poses, RGB-D tests and the real backend. Make the
        # independent-view check deterministic on uniform synthetic images.
        from unittest.mock import patch
        with TemporaryDirectory() as d, patch.object(Backend,'_distinct_views',lambda self,a,b:
                abs(a['T_local_camera'][0,3]-b['T_local_camera'][0,3])>=.12):
            b=Backend(dict(structural_floor=True,shadow_mode=True,keyframe_seconds=.5),store_dir=d)
            self.assertEqual(b.snapshot()['floor_patch_overlaps'],[])
            for robot in ('a','b'):
                tracker=SourceFloorTracks()
                for seq in ((1,2,3) if robot=='a' else (1,2,3,4,5,6)):
                    f=frame(robot,seq,.15*seq)
                    observe(tracker,f)
                    if robot=='b' and seq>3:
                        # Revisit overlapping floor as a new fragment later.
                        f['surfaces']=[dict(f['surfaces'][0],local_id='floorseg:2',entity_id='floor:2')]
                    b.ingest(f)
            cmd=dict(action='anchor',robot_id='b',reference_robot_id='a',T_reference_local=np.eye(4))
            b.command(cmd)
            rows=b.snapshot()['floor_patch_overlaps']
            self.assertEqual(len(rows),2)
            self.assertTrue(all(row['reason']=='competing_floor_footprints' for row in rows))
            self.assertFalse(b.entity_links)
            self.assertFalse(any(len(g['members'])>1 for g in b.snapshot()['global_entities']))
            self.assertEqual(Backend.replay(d).snapshot()['floor_patch_overlaps'],rows)
            b.entity_exclusions.add(identifier('entity_link',*rows[0]['members']))
            b._update_entities()
            self.assertEqual(b.snapshot()['floor_patch_overlaps'],rows[1:])
            b.command(dict(action='clear_anchor',robot_id='b'))
            self.assertFalse(b.snapshot()['floor_patch_overlaps'])
            b.command(cmd)
            self.assertTrue(b.snapshot()['floor_patch_overlaps'])
            first=frame('b',1,0.);first.update(session_id='second-session',integration_allowed=False)
            self.assertFalse(b.ingest(first)['floor_patch_overlaps'])

    def test_raster_reserves_floor_and_original_tracks_on_overflow(self):
        f=frame('a',1);floor=observe(SourceFloorTracks(),f)
        proj=projection_from_keyframe(f,0)
        self.assertIn('floor:1',proj.mask_ids)
        self.assertGreater(np.count_nonzero(proj.mask_owners),3000)
        blank=np.zeros(f['depth'].shape,bool)
        crowded=[('mask:part:'+str(i),blank.copy()) for i in range(34)]
        crowded[-1][1][155,80]=True
        added=add_mask_tracks(proj,[*crowded,('mask:original',blank),*floor],f['depth'].shape)
        self.assertEqual(len(added.mask_ids),32)
        self.assertEqual(added.mask_owners.dtype,np.uint32)
        self.assertIn('mask:original',added.mask_ids);self.assertIn('floor:1',added.mask_ids)
        self.assertIn(_OVERFLOW,added.mask_ids)
        gid='a'*20
        _,ix,_,styles=_label_styles(added,{'floor:1':gid})
        self.assertEqual(styles[ix[154,80]][2],gid);self.assertIsNone(styles[ix[155,80]][2])
        s=f['surfaces'][0];f['surfaces']=[*[dict(s,entity_id=name) for name,_ in crowded],dict(s,entity_id='mask:original'),s]
        recorded=projection_from_keyframe(f,0.);self.assertIn(_OVERFLOW,recorded.mask_ids)
        self.assertIn('mask:original',recorded.mask_ids);self.assertIn('floor:1',recorded.mask_ids)
