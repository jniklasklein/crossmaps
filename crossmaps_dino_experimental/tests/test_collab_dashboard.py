"""Live loopback HTTP tests; no ROS, model weights, or robot required."""
import http.client
import json
import unittest

from collab_dashboard import CollaborativeDashboard


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.commands = []
        self.state = {"schema": "test", "robots": [{"robot_id": "A"}], "revision": 1}

        def command(value):
            self.commands.append(value)
            return {"ok": True, "message": "applied"}

        self.dashboard = CollaborativeDashboard(lambda: self.state, command,
            lambda robot, view: (b"sample-image", "image/jpeg") if (robot, view) == ("A", "rgb") else None,
            port=0).start()
        self.addCleanup(self.dashboard.close)

    def request(self, method="GET", path="/api/state", payload=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.dashboard.port, timeout=3)
        connection.request(method, path, payload, headers or {})
        response = connection.getresponse()
        result = response.status, dict(response.getheaders()), response.read()
        connection.close()
        return result

    def command_headers(self):
        _, _, body = self.request()
        return {"Content-Type": "application/json", "X-CrossMaps-Token": json.loads(body)["_dashboard"]["command_token"]}

    def test_state_without_mutating_provider(self):
        status, headers, body = self.request()
        self.assertEqual(status, 200)
        state = json.loads(body)
        self.assertTrue(state["_dashboard"]["commands_enabled"])
        self.assertEqual(state["robots"][0]["robot_id"], "A")
        self.assertNotIn("_dashboard", self.state)
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertIn("frame-ancestors 'none'", headers["Content-Security-Policy"])

    def test_scene_snapshot_is_optional_read_only_and_never_http_cached(self):
        self.assertEqual(self.request(path='/api/scene-graph')[0],503)
        graph=dict(schema='crossmaps_scene_graph_v1',revision=7,nodes=[],edges=[])
        self.dashboard.scene_graph_provider=lambda:graph
        status, headers, body=self.request(path='/api/scene-graph')
        self.assertEqual((status,headers['Cache-Control'],json.loads(body)),(200,'no-store',graph))
        self.assertEqual(self.request(path='/api/scene-overlay')[0],503)
        self.dashboard.scene_overlay_provider=lambda:{'revision':7,'nodes':[]}
        status, headers, body=self.request(path='/api/scene-overlay')
        self.assertEqual((status,headers['Cache-Control'],json.loads(body)),(200,'no-store',{'revision':7,'nodes':[]}))
        self.assertEqual(self.commands,[])

    def test_static_allowlist_and_traversal(self):
        for path, content in (("/", b"CrossMaps"), ("/app.js", b"buildCloud"), ("/styles.css", b".topbar")):
            status, _, body = self.request(path=path)
            self.assertEqual(status, 200)
            self.assertIn(content, body)
        for path in ("/../collab_dashboard.py", "/%2e%2e/collab_dashboard.py", "/api/secrets"):
            self.assertEqual(self.request(path=path)[0], 404)

    def test_image_routing_and_parameters(self):
        status, headers, body = self.request(path="/api/image?robot=A&view=rgb")
        self.assertEqual((status, headers["Content-Type"], body), (200, "image/jpeg", b"sample-image"))
        self.assertNotIn("X-CrossMaps-Visible-Shared-Ids",headers)
        self.assertEqual(self.request(path="/api/image?robot=B&view=rgb")[0], 404)
        self.assertEqual(self.request(path="/api/image?robot=../../file&view=rgb")[0], 400)
        self.assertEqual(self.request(path="/api/image?robot=A&view=../../file")[0], 400)

    def test_capture_is_explicit_and_never_falls_back_to_latest(self):
        base = "/api/image?robot=A&view=rgb&capture="
        capture = "b"*20
        self.assertEqual(self.request(path=base+capture)[0], 404)
        for suffix in ("", "b"*21, "../test", capture+"&capture="+capture):
            self.assertEqual(self.request(path=base+suffix)[0], 400)
        self.dashboard.replay_image_provider = lambda robot, view, key: (
            ((b"frame", "image/jpeg", None, "c"*32), "capture_owners_v1")
            if (robot, view, key) == ("A", "shared_entity", capture) else None)
        self.assertEqual(self.request(path=base+capture)[0], 404)
        status, headers, body = self.request(path=base.replace("rgb", "shared_entity")+capture)
        self.assertEqual((status, body), (200, b"frame"))
        self.assertEqual(headers["X-CrossMaps-Capture"], capture)
        self.assertEqual(headers["X-CrossMaps-Ownership-Kind"], "capture_owners_v1")
        self.assertEqual(headers["X-CrossMaps-Identity-Revision"], "c"*32)

    def test_query_needs_same_origin_token_and_never_runs_command(self):
        from collab_dashboard import QueryUnavailable
        token=json.loads(self.request()[2])['_dashboard']['command_token']
        headers={'Content-Type':'application/json','X-CrossMaps-Token':token}
        payload=json.dumps({'robot':'A','mode':'entities','text':'ceramic bowl'})
        self.assertEqual(self.request('POST','/api/query',payload,{'Content-Type':'application/json'})[0],403)
        self.assertEqual(self.request('POST','/api/query',payload,dict(headers,Origin='http://wrong.example'))[0],403)
        self.assertEqual(self.request('POST','/api/query',payload,headers)[0],503)
        self.dashboard.text_query_provider=lambda req:dict(ok=True,**req)
        status,_,body=self.request('POST','/api/query',payload,headers)
        self.assertEqual((status,json.loads(body)['text'],self.commands),(200,'ceramic bowl',[]))
        self.assertEqual(self.request('POST','/api/query',' '*2049,headers)[0],413)
        def missing(_):raise QueryUnavailable('no current evidence')
        self.dashboard.text_query_provider=missing
        self.assertEqual(self.request('POST','/api/query',payload,headers)[0],503)

    def test_recording_search_has_its_own_local_provider_and_token(self):
        from unittest.mock import Mock
        path = "/api/inspect/query"
        request = {"scene": "Apart-0", "text": "bed"}
        payload = json.dumps(request)
        headers = self.command_headers()
        self.assertEqual(self.request(path="/api/inspect/session")[0], 404)
        self.assertEqual(self.request("POST", path, payload, headers)[0], 503)
        search = self.dashboard.inspection = Mock()
        search.query.return_value = {"results": []}
        status, _, body = self.request(path="/api/inspect/session")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["_dashboard"]["command_token"], headers["X-CrossMaps-Token"])
        self.assertEqual(self.request("POST", path, payload)[0], 403)
        self.assertEqual(self.request("POST", path, payload, dict(headers, Origin="http://elsewhere"))[0], 403)
        self.assertEqual(self.request("POST", path, " " * 2049, headers)[0], 413)
        self.assertEqual(self.request("POST", path, payload, headers)[0], 200)
        search.query.assert_called_once_with(request)
        self.assertFalse(self.commands)
        self.assertEqual(self.request(path="/inspect-search.js")[0], 200)

    def test_age_belongs_to_the_served_image_only(self):
        self.dashboard.image_provider = lambda *_: (b'old', 'image/jpeg', 188.75)
        status, headers, data = self.request(path="/api/image?robot=A&view=rgb")
        self.assertEqual((status, headers["X-CrossMaps-Image-Age-S"], data), (200, "188.750", b'old'))
        self.dashboard.image_provider = lambda *_: (b'recorded', 'image/jpeg', None)
        self.assertNotIn("X-CrossMaps-Image-Age-S", self.request(path="/api/image?robot=A&view=rgb")[1])
        self.dashboard.image_provider = lambda *_: (b'bad', 'image/jpeg', float('nan'))
        self.assertEqual(self.request(path="/api/image?robot=A&view=rgb")[0], 500)

    def test_shared_image_passes_its_graph_revision_even_without_live_age(self):
        revision='058a'*8
        path="/api/image?robot=A&view=shared_entity"
        self.dashboard.image_provider=lambda *_:(b'projected-image','image/jpeg',None,revision)
        status,headers,data=self.request(path=path)
        self.assertEqual((status,headers["X-CrossMaps-Identity-Revision"],data),(200,revision,b'projected-image'))
        self.assertNotIn("X-CrossMaps-Image-Age-S",headers)
        self.assertNotIn("X-CrossMaps-Visible-Shared-Ids",headers)  # older image provider: unknown, not empty
        for invalid in [(b'old','image/jpeg',None),(b'old','image/jpeg',0.,'bad\r\nheader')]:
            self.dashboard.image_provider=lambda *_:invalid
            self.assertEqual(self.request(path=path)[0],500)

    def test_visible_shared_ids_bound_to_the_served_jpeg(self):
        path="/api/image?robot=A&view=shared_entity"
        base=(b'projected','image/jpeg',.1,'f'*32)
        many=tuple(format(i,'020x') for i in range(64))
        for visible,truncated in [((),False),(('c'*20,),False),(many,True)]:
            self.dashboard.image_provider=lambda *_:base+(visible,truncated)
            code,h,payload=self.request(path=path)
            self.assertEqual((code,payload),(200,b'projected'))
            self.assertEqual(json.loads(h['X-CrossMaps-Visible-Shared-Ids']),list(visible))
            self.assertEqual(h['X-CrossMaps-Visible-Shared-Ids-Truncated'],str(int(truncated)))
        for invalid in [(None,False),(('bad\r\nvalue',),False),(('a'*20,)*2,False),
                        (many+('e'*20,),False),((),True),((),1)]:
            self.dashboard.image_provider=lambda *_:base+invalid
            code,h,_=self.request(path=path)
            self.assertEqual(code,500)
            self.assertNotIn('X-CrossMaps-Visible-Shared-Ids',h)

    def test_identity_evidence_gets_are_scoped_and_read_only(self):
        link, member, frame = 'a'*20, 'b'*20, 'c'*20
        self.dashboard.identity_provider = lambda key: {'id': key, 'state': 'proposed'} if key == link else None
        self.dashboard.witness_provider = lambda *ids: b'witness-jpeg' if ids == (link, member, frame) else None
        root = '/api/identity/'
        status, headers, data = self.request(path=root+link)
        self.assertEqual((status, json.loads(data)['id']), (200, link))
        status, headers, data = self.request(path=f'{root}{link}/{member}/{frame}.jpg')
        self.assertEqual((status, headers['Content-Type'], data), (200, 'image/jpeg', b'witness-jpeg'))
        for path in (member, f'{link}/{frame}/{member}.jpg', f'{link}/../{frame}.jpg', 'state.json', link+'extra'):
            self.assertEqual(self.request(path=root+path)[0], 404)
        self.assertEqual(self.commands, [])

    def test_token_required_and_valid_command(self):
        payload = json.dumps({"action": "set_shadow_mode", "enabled": True})
        self.assertEqual(self.request("POST", "/api/command", payload, {"Content-Type": "application/json"})[0], 403)
        self.assertEqual(self.commands, [])
        status, _, body = self.request("POST", "/api/command", payload, self.command_headers())
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(body)["ok"])
        self.assertEqual(self.commands, [{"action": "set_shadow_mode", "enabled": True}])

    def test_origin_and_dns_rebinding_rejected(self):
        headers = self.command_headers()
        headers["Origin"] = "https://attacker.example"
        self.assertEqual(self.request("POST", "/api/command", '{"action":"save"}', headers)[0], 403)
        self.assertEqual(self.request(headers={"Host": "attacker.example"})[0], 403)
        self.assertEqual(self.commands, [])

    def test_clear_anchor_and_identity_review_actions_are_routed(self):
        headers = self.command_headers()
        for payload in ({'action': 'clear_anchor', 'robot_id': 'A'},
                        {'action': 'accept_entity_link', 'id': 'link-1'},
                        {'action': 'unlink_entities', 'id': 'link-1'}):
            self.assertEqual(self.request('POST', '/api/command', json.dumps(payload), headers)[0], 200)
            self.assertEqual(self.commands[-1], payload)

    def test_storage_preview_and_confirmation_require_same_origin_token(self):
        headers = self.command_headers()
        headers['Origin'] = f'http://127.0.0.1:{self.dashboard.port}'
        payloads = [
            {'action': 'prepare_storage', 'operation': 'rebuild_current'},
            {'action': 'prepare_storage', 'operation': 'delete_runs', 'run_ids': ['recording-one']},
            {'action': 'confirm_storage', 'token': 'application-preview-token'},
        ]
        for payload in payloads:
            with self.subTest(action=payload):
                status, _, body = self.request('POST', '/api/command', json.dumps(payload), headers)
                self.assertEqual(status, 200)
                self.assertTrue(json.loads(body)['ok'])
                self.assertEqual(self.commands[-1], payload)
        self.assertEqual(self.commands, payloads)

    def test_storage_commands_cannot_bypass_auth_or_origin_checks(self):
        valid = self.command_headers()
        same_origin = f'http://127.0.0.1:{self.dashboard.port}'
        invalid_headers = [
            {'Content-Type': 'application/json', 'Origin': same_origin},
            {**valid, 'Origin': same_origin, 'X-CrossMaps-Token': 'wrong-dashboard-token'},
            {**valid, 'Origin': 'https://attacker.example'},
            {**valid, 'Origin': 'http://127.0.0.1:1'},
            {**valid, 'Origin': 'http://attacker.example', 'Host': 'attacker.example'},
        ]
        for action in ('prepare_storage', 'confirm_storage'):
            payload = json.dumps({'action': action, 'operation': 'delete_runs',
                                  'run_ids': ['recording-one'], 'token': 'application-preview-token'})
            for headers in invalid_headers:
                with self.subTest(action=action, headers=headers):
                    self.assertEqual(self.request('POST', '/api/command', payload, headers)[0], 403)
        self.assertEqual(self.commands, [])

    def test_storage_confirmation_is_not_a_get_side_effect(self):
        self.assertEqual(self.request('GET', '/api/command?action=confirm_storage&token=preview')[0], 404)
        self.assertEqual(self.commands, [])

    def test_unknown_nonfinite_and_oversized_commands(self):
        headers = self.command_headers()
        for body in ('{"action":"move_robot"}', '[]', '{"action":"anchor","x":NaN}', 'broken'):
            self.assertEqual(self.request("POST", "/api/command", body, headers)[0], 400)
        self.assertEqual(self.request("POST", "/api/command", " " * 65537, headers)[0], 413)
        self.assertEqual(self.commands, [])

    def test_provider_failure_is_contained(self):
        self.dashboard.state_provider = lambda: (_ for _ in ()).throw(RuntimeError("private-path"))
        status, _, body = self.request()
        self.assertEqual(status, 500)
        self.assertNotIn(b"private-path", body)
        self.dashboard.state_provider = lambda: self.state
        self.assertEqual(self.request()[0], 200)

    def test_json_content_type_required(self):
        headers = self.command_headers()
        headers["Content-Type"] = "text/plain"
        self.assertEqual(self.request("POST", "/api/command", '{"action":"save"}', headers)[0], 415)

    def test_lifecycle_idempotent(self):
        port = self.dashboard.port
        self.dashboard.start()
        self.assertEqual(self.dashboard.port, port)
        self.dashboard.close()
        self.dashboard.close()


if __name__ == "__main__":
    unittest.main()
