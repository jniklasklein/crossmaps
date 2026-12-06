"use strict";
const { test } = require("node:test");
const assert = require("node:assert/strict");
const { identityContent, selectedWitness, witnessImage, identityRequestReader, identityLinkSignature, identityFromHash, installIdentityInspector } = require("../collab_dashboard/app.js");

const member = {
  id: "member", robot_id: "rover <a>", session_id: "session", local_id: 1,
  distinct_views: true, distinct_pair: ["f2", "f1"],
  views: [{ frame_id: "fresh", seq: 3, projected_points: 0 }, { frame_id: "f2", seq: 2, projected_points: 12, surface_ids: [5, 6] },
    { frame_id: "f1", seq: 1, projected_points: 10, surface_ids: [5] }]
};
const detail = { id: "link", state: "proposed", alignment_valid: true, evidence_scope: "last_compatible",
  blocking_reasons: ["No distinct views on rover B.", "<untrusted>"], dino: .92, clip: null, overlap: .8,
  members: [member, { id: "other", robot_id: "B", session_id: "other session", local_id: 0, views: [] }] };

test("PLY exports only finite measured shared-world samples with explicit state and color",()=>{
  const {measuredSurfacePly}=require("../collab_dashboard/app.js");
  const geometry={frame:"shared_world",units:"m",limit:512,points:[[1.001,2,1.11,2],[2,0,-.04,3]]};
  const d={...detail,state:"accepted",active:true,merged:true,evidence_scope:"current",
    current_boundary:{kind:"sparse_current_owner_support_v1",revision:7,cells:2,geometry}};
  const ply=measuredSurfacePly(d);
  assert.match(ply,/element vertex 2\n/);
  assert.match(ply,/property uchar support_state\nend_header\n1.001000 2.000000 1.110000 66 224 207 2\n/);
  assert.match(ply,/2.000000 0.000000 -0.040000 244 80 118 3\n$/);
  assert.match(identityContent(d,new Map()),/Download measured surface \(.ply\)/);
  for(const patch of [{points:[]},{points:Array(513).fill([0,0,0,1])},{points:[[0,0,Infinity,0]]},
                      {points:[[0,0,0,9]]},{frame:"local"}]) {
    const malformed={...d,current_boundary:{...d.current_boundary,geometry:{...geometry,...patch}}};
    assert.equal(measuredSurfacePly(malformed),null);
    assert.doesNotMatch(identityContent(malformed,new Map()),/Download measured surface/);
  }
  assert.equal(measuredSurfacePly({...d,state:"rejected"}),null);
});

test("live sparse boundary breakdown is bounded, current, not a dense camera accuracy",()=>{
  const boundary={kind:"sparse_current_owner_support_v1",cells:10,corroborated:5,
    tentative:3,disputed:2,bilateral:4,single_source:1,cell_m:.04,max_hit_gap_m:.025,min_camera_baseline_m:.15,
    coverage:{"A<&>":{scanned:20,retained:30,owner_captures:10,owner_points_sampled:50,owner_points_available:100}}};
  const d={...detail,state:"accepted",active:true,merged:true,evidence_scope:"current",current_boundary:boundary};
  const html=identityContent(d,new Map());
  for (const t of ["Current measured 3-D surface support","5 of 10","4 across rovers","3 tentative; 2 disputed",
    "A&lt;&amp;&gt;","20 / 30 retained captures","50 / 100 retained owner points","not a dense mask","Refresh"])assert.ok(html.includes(t),t);
  for(const patch of [{merged:false},{active:false},{alignment_valid:false},{evidence_scope:"last_compatible"},{current_boundary:null}]){
    assert.doesNotMatch(identityContent({...d,...patch},new Map()),/Current measured 3-D surface support/);
  }
});

test("capture RGB-D evidence distinguishes four captures from a viewpoint change on both rovers", () => {
  const html = identityContent({...detail, confirmation_method:"capture_rgbd",
    thresholds:{corroboration_translation:.12, corroboration_rotation_deg:6}}, new Map());
  assert.match(html, /in both directions/);
  assert.match(html, /viewpoint change on at least one/);
  assert.doesNotMatch(html, /Each rover needs two visibly different/);
});

test("stored comparison shows source, scores, actual blockers and historical status without presenting commands", () => {
  const html = identityContent(detail, new Map());
  for (const s of ["rover &lt;a&gt;", "local entity 0", "other session", "DINO 0.92", "CLIP —", "3D overlap 0.80",
    "No distinct views on rover B.", "Historical evidence", "No retained keyframe", "corroborating view", "surface IDs: 5, 6"]) assert.ok(html.includes(s), s);
  assert.doesNotMatch(html, /data-action|<untrusted>/);
  assert.equal((html.match(/<img /g) || []).length, 1);
  assert.match(html, /src="\/api\/identity\/link\/member\/f2.jpg"/);
});
test("preserves selected witness on refresh, falls back if evicted, and supports explicitly selecting an image without pixels", () => {
  assert.equal(selectedWitness(member, "evicted").frame_id, "f2");
  assert.equal(selectedWitness(member, "fresh").frame_id, "fresh");
  assert.match(identityContent(detail, new Map([["member", "f1"]])), /f1.jpg/);
  assert.doesNotMatch(witnessImage("link", member, selectedWitness(member, "fresh")), /<img/);
  assert.match(witnessImage("link", member, { frame_id: "x/y", projected_points: 1 }), /member\/x%2Fy.jpg/);
});
test("comparison opens the exact matched pair; custom views and old recordings do not imply a pair score", () => {
  const other = { ...member, id: "other", views: [{frame_id: "g2", projected_points: 4}, {frame_id: "g1", projected_points: 5}] };
  const d = { ...detail, members: [member, other], capture_examples: [
    {frames: ["fresh", "g2"], dino: 1}, {frames: ["f1", "g1"], fine_overlap: .75, dino: .86}] };
  const html = identityContent(d, new Map());
  assert.match(html, /member\/f1.jpg/); assert.match(html, /other\/g1.jpg/);
  assert.match(html, /Pair 1 · fine overlap 0.75 · DINO 0.86/);
  assert.doesNotMatch(html, /Pair 2|No pair score/);
  const manual = identityContent(d, new Map([["other", "g2"]]));
  assert.match(manual, /other\/g2.jpg/); assert.match(manual, /No pair score/);
  assert.match(identityContent(detail, new Map()), /exact matched capture pair is not available/);
});
test("polling unrelated changes does not invalidate an open comparison; review changes, shadow changes and eviction do", () => {
  const s = { revision: 1, shadow_mode: false, entity_links: [{ id: "link", state: "proposed" }] };
  assert.equal(identityLinkSignature(s, "link"), identityLinkSignature({ ...s, revision: 8, entity_links: [...s.entity_links, { id: "elsewhere" }] }, "link"));
  assert.notEqual(identityLinkSignature(s, "link"), identityLinkSignature({ ...s, shadow_mode: true }, "link"));
  assert.notEqual(identityLinkSignature(s, "link"), identityLinkSignature({ ...s, entity_links: [{ id: "link", state: "accepted" }] }, "link"));
  assert.equal(identityLinkSignature({ ...s, entity_links: [] }, "link"), null);
});
test("details are demand-loaded; switching or closing before completion cannot display stale evidence", async () => {
  const pending = [], seen = [];
  const reader = identityRequestReader((id, signal) => new Promise((resolve, reject) => pending.push({ id, signal, resolve, reject })));
  const open = id => reader.load(id, data => seen.push(data.id), err => seen.push(err.message));
  assert.equal(pending.length, 0);
  const a = open("a"), b = open("b");
  assert.ok(pending[0].signal.aborted);
  pending[1].resolve({ id: "b", members: [] }); await b;
  pending[0].resolve({ id: "a", members: [] }); await a;
  const c = open("c"); reader.cancel(); pending[2].reject(new Error("late")); await c;
  assert.deepEqual(seen, ["b"]);
  const d = open("d"); pending[3].resolve({ id: "e", members: [] }); await d;
  assert.match(seen[1], /does not match/);
});
test("deep links are exact, read-only and scoped to one link", () => {
  const id = "0123456789abcdef0123";
  assert.equal(identityFromHash("#identity/" + id), id);
  for (const hash of ["", "#identity/no", "#identity/" + id + ".jpg", "#identity/" + id + "/extra", "#other/" + id, "#identity/%2Fetc"]) assert.equal(identityFromHash(hash), null);
});
test("direct link opens once after the first state, survives polling, clears on close, and honors later hash navigation", async (t) => {
  const a = "0123456789abcdef0123", b = "1123456789abcdef0123", requests = [];
  function target(extra = {}) {
    return Object.assign(new EventTarget(), { replaceChildren() {}, showModal() { this.open = true; }, close() { this.open = false; this.dispatchEvent(new Event("close")); } }, extra);
  }
  const location = { hash: "#identity/" + a, pathname: "/replay", search: "?s=test" }, urls = [];
  const win = target({ location, history: { replaceState(_, __, url) { urls.push(url); location.hash = ""; } } });
  const els = new Map(), $ = (id) => { if (!els.has(id)) els.set(id, target()); return els.get(id); };
  const before = Object.fromEntries(["document", "window", "fetch"].map(k => [k, Object.getOwnPropertyDescriptor(globalThis, k)]));
  t.after(() => { for (const [k, desc] of Object.entries(before)) { if (desc) Object.defineProperty(globalThis, k, desc); else delete globalThis[k]; } });
  const downloads=[];
  globalThis.document = target({ querySelectorAll: () => [],body:{appendChild(){}},
    createElement:tag=>({click(){downloads.push([tag,this.download,this.href.startsWith("blob:")]);},remove(){}}) });
  globalThis.window = win;
  globalThis.fetch = async (url, opts) => {
    requests.push(url); assert.equal(opts.method || "GET", "GET");
    return { ok: true, json: async () => ({ id: url.split("/").pop(), members: [],active:true,merged:true,
      state:"accepted",alignment_valid:true,evidence_scope:"current",current_boundary:{revision:1,cells:1,
        kind:"sparse_current_owner_support_v1",geometry:{frame:"shared_world",units:"m",limit:512,points:[[1,2,3,2]]}} }) };
  };
  const state = {revision:1, entity_links: [{ id: a }, { id: b }]};
  const inspector = installIdentityInspector($, () => state);
  assert.deepEqual(requests, []);
  inspector.checkSnapshot(); inspector.checkSnapshot();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal($("identity-inspector").open, true); assert.deepEqual(requests, ["/api/identity/" + a]);
  const surfaceButton={disabled:false};
  $("identity-content").closest=s=>s==="[data-download-surface]"?surfaceButton:null;
  $("identity-content").querySelector=s=>s==="[data-download-surface]"?surfaceButton:null;
  $("identity-content").dispatchEvent(new Event("click"));
  assert.deepEqual(downloads,[["a",`crossmaps-link-${a}-r1.ply`,true]]);
  state.revision=2;inspector.checkSnapshot();
  assert.equal(surfaceButton.disabled,true);$("identity-content").dispatchEvent(new Event("click"));
  assert.equal(downloads.length,1);
  assert.match($("identity-status").textContent,/Refresh to use current geometry/);
  let hidden=false;
  $("identity-content").querySelector=selector=>selector==="[data-current-boundary]" ? {remove(){hidden=true;}} : null;
  state.entity_links[0].state="rejected";inspector.checkSnapshot();
  assert.equal(hidden,true);assert.deepEqual(requests,["/api/identity/"+a]);
  $("identity-inspector").close(); inspector.checkSnapshot();
  assert.deepEqual(urls, ["/replay?s=test"]); assert.equal($("identity-inspector").open, false);
  location.hash = "#identity/" + b; win.dispatchEvent(new Event("hashchange"));
  assert.deepEqual(requests, ["/api/identity/" + a, "/api/identity/" + b]);
  location.hash = ""; win.dispatchEvent(new Event("hashchange"));
  assert.equal($("identity-inspector").open, false);
});
