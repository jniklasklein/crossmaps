"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const { abortableDecode, receivedImageAge, frameWarning, healthPresentation, roverHealthCard, roverCardRenderer } = require("../collab_dashboard/app.js");
const { cameraViews, cameraLegend, syncCameraContext, currentSharedReply, imageCaption } = require("../collab_dashboard/app.js");
const { initialCameraView, parseVisibleSharedIds, sharedCameraComparison } = require("../collab_dashboard/app.js");

test("replay offers only retained image modes and a source-relative keyframe cursor", () => {
  const { cameraChoices, replayCursor } = require("../collab_dashboard/app.js");
  assert.deepEqual(cameraChoices("recorded_replay", true).map(([v])=>v), ["rgb","shared_entity","depth"]);
  assert.deepEqual(cameraChoices("live", true), Object.entries(cameraViews));
  assert.equal(cameraChoices("live", false).some(([v])=>v==="local_objects"), false);
  const id = "a".repeat(20), frames = [{id,offset_s:0},{id:"b".repeat(20),offset_s:61.529}];
  assert.deepEqual(replayCursor(frames,0),{id,label:"1 / 2 · +0.0 s"});
  assert.equal(replayCursor(frames,1).label,"2 / 2 · +61.5 s");
  assert.equal(replayCursor(frames,2),null);
  assert.equal(replayCursor([{id:"bad",offset_s:0}],0),null);
});

test("shared-camera deep link is opt-in, RGB remains default", () => {
  assert.equal(initialCameraView("?camera=shared_entity"), "shared_entity");
  for (const search of ["", "?camera=entities", "?camera=__proto__", "?other=shared_entity"])
    assert.equal(initialCameraView(search), "rgb");
});

test("visible ID metadata distinguishes absent, empty, malformed, and truncated results", () => {
  const id = "a".repeat(20);
  assert.deepEqual(parseVisibleSharedIds("[]", null), {ids:[],truncated:false});
  assert.deepEqual(parseVisibleSharedIds(JSON.stringify([id,id]), "1"), {ids:[id],truncated:true});
  for (const raw of [null, "", "{}", "null", "garbage", '["unknown"]', JSON.stringify(Array(65).fill(id))])
    assert.equal(parseVisibleSharedIds(raw, "0"), null);
  assert.equal(parseVisibleSharedIds("[]","maybe"), null);
});

test("compare only visible IDs on both displayed session- and revision-matched JPEGs", () => {
  const [a,b,c] = ["a","b","c"].map(k=>k.repeat(20));
  const robots = ["A","B"].map(robot_id=>({robot_id,session_id:robot_id+"s",shared_entity_revision:robot_id+"r"}));
  const [left,right]=robots.map((r,i)=>({session:r.session_id,sharedRevision:r.shared_entity_revision,displayedSharedRevision:r.shared_entity_revision,
    url:"jpeg"+i,view:"shared_entity",visibleSharedIds:{ids:i?[a,c]:[a,b],truncated:false}}));
  const cameras=new Map([["A",left],["B",right]]), text=(p=true)=>sharedCameraComparison(robots,cameras,true,p);
  assert.equal(text(), `1 in common: ${a}`);
  assert.match(text(false),/paused.*1 in common/i);
  assert.match(sharedCameraComparison(robots,cameras,false),/disconnected/i);
  right.visibleSharedIds.truncated=true; assert.match(text(),/at least 1/i);
  right.visibleSharedIds.ids=[]; assert.match(text(),/subset.*incomplete/i);
  right.visibleSharedIds.truncated=false; assert.match(text(),/No confirmed ID/);
  right.visibleSharedIds=null; assert.match(text(),/not reported/i);
  right.visibleSharedIds={ids:[a],truncated:false};
  for (const changes of [{url:null},{session:"old"},{sharedRevision:"old"},{displayedSharedRevision:"old"}]) {
    const prev={...right}; Object.assign(right,changes);
    assert.match(text(),/Waiting for both/); assert.doesNotMatch(text(false),new RegExp(a)); Object.assign(right,prev);
  }
  right.view="entities"; assert.match(text(),/Select Shared entity IDs/);
  left.view="entities"; assert.equal(text(),"");
});

test("local and shared views retain separate labels in live and recorded sessions", () => {
  assert.equal(cameraViews.entities,"Local entity IDs");
  assert.equal(cameraViews.local_objects,"Local objects (recovered)");
  assert.match(cameraLegend("local_objects","live"),/not shared/);
  assert.match(cameraLegend("local_objects","live",null,{scope:"capture_local_measurements_only"}),/measured samples only/);
  assert.equal(cameraViews.shared_entity,"Shared entity IDs");
  assert.match(cameraLegend("entities","live"),/this rover only/i);
  assert.match(cameraLegend("shared_entity","live"),/confirmed ID and color across rovers/);
  assert.match(cameraLegend("shared_entity","recorded_replay"),/measured support, not full masks/);
  assert.match(cameraLegend("shared_entity","recorded_replay","capture_owners_v1"),/capture-time ownership masks/);
  assert.equal(cameraLegend("segments","live"),"");
  assert.match(imageCaption({}, "shared_entity", {mode:"live",available:true,age:6}),/Last mapped overlay.*6.0 s old/);
  assert.match(imageCaption({}, "shared_entity", {mode:"recorded_replay",available:true}),/Recorded shared-ID projection · not live/);
});

test("unlink, session reset, and lost revision invalidate displayed and pending shared images, even when paused", () => {
  const cam={session:"s1",url:"oldSharedJPEG",sharedRevision:"r1",generation:1,view:"shared_entity",paused:true};
  const invalidate=(c)=>{ c.generation++; c.url=null; };
  assert.equal(currentSharedReply(cam,"r1","r1",1),true);
  assert.equal(currentSharedReply(cam,"r1",null,1),false);
  syncCameraContext(cam,{session_id:"s1",shared_entity_revision:"r2"},invalidate);
  assert.equal(cam.url,null); assert.equal(cam.generation,2);
  assert.equal(currentSharedReply(cam,"r1","r1",1),false); // in-flight pre-unlink response
  assert.equal(currentSharedReply(cam,"r2","r1",2),false); // snapshot newer than image
  assert.equal(currentSharedReply(cam,"r2","r3",2),false); // image newer than snapshot
  assert.equal(currentSharedReply(cam,"r2","r2",2),true);
  syncCameraContext(cam,{session_id:"s1",shared_entity_revision:"r2"},invalidate);
  assert.equal(cam.generation,2); // unchanged mapping: no flicker
  syncCameraContext(cam,{session_id:"s1"},invalidate);
  assert.equal(cam.generation,3); assert.equal(currentSharedReply(cam,null,null,3),false);
  cam.view="entities"; cam.url="localJPEG";
  syncCameraContext(cam,{session_id:"s1",shared_entity_revision:"r3"},invalidate);
  assert.equal(cam.url,"localJPEG"); // local labels don't depend on a shared link
  syncCameraContext(cam,{session_id:"s2",shared_entity_revision:"r3"},invalidate);
  assert.equal(cam.url,null); assert.equal(cam.generation,4);
});

test("status summaries separate camera recovery, missing pose and an expired wait without dumping ROS exceptions inline", () => {
  const robot = {robot_id:"A", domain:0, session_id:"new", frame_age_s:.5};
  const issue = "Timestamped TF unavailable: Lookup would require extrapolation into the future. Requested time 1795183709.404347 …";
  const waiting = roverHealthCard({...robot, health:{status:"waiting_for_tf", last_error:issue, tf_coverage_lag_s:.117}});
  assert.match(waiting.summary,/pose at image capture time/);
  assert.doesNotMatch(waiting.summary,/1795183709/);
  assert.ok(waiting.diagnostics.includes(issue));
  assert.match(waiting.diagnostics,/coverage lag \(s\): 0.117/);
  const expired = roverHealthCard({...robot, health:{status:"waiting_for_tf", last_error:"Timestamped TF wait expired",tf_wait_expired:2}});
  assert.match(expired.summary,/frame skipped/);
  assert.match(expired.diagnostics,/expirations: 2/);
  const recovering = roverHealthCard({...robot, health:{status:"waiting_for_camera_relay"}, pose_quality:{status:"timestamped_tf_unavailable"}});
  assert.equal(recovering.label,"Camera recovery");
  assert.match(recovering.summary,/backup feed/);
  const rejected = {...robot, pose_quality:{status:"timestamped_tf_unavailable"},
    health:{status:"input_rejected",timing_status:"frame_stale_on_arrival",last_error:"source frame arrived too late"}};
  assert.equal(roverHealthCard(rejected).label,"Input rejected");
  assert.equal(roverHealthCard({...rejected,health:{...rejected.health,timing_status:"timestamped_tf_wait_expired"}}).label,"Waiting for TF");
  assert.equal(roverHealthCard({...robot, status:"processing"}).label, roverHealthCard(robot).label);
});

test("short TF lookup is routine only with a recently completed map update; long or expired waits remain visible", () => {
  const robot = {frame_age_s:.3, map_update_age_s:1, map_observation_age_s:13,
    health:{status:"waiting_for_tf",pending_wait_s:.2}};
  const sync = roverHealthCard(robot);
  assert.equal(sync.label,"Live"); assert.match(sync.summary,/Synchronizing/);
  assert.equal(sync.values[2],"1.0 s"); assert.match(sync.diagnostics,/Last mapped input age \(s\): 13/);
  for (const bad of [{map_update_age_s:20}, {map_update_age_s:undefined},
    {health:{...robot.health,pending_wait_s:2}}, {health:{...robot.health,timing_status:"timestamped_tf_wait_expired"}}])
    assert.equal(roverHealthCard({...robot,...bad}).label,"Waiting for TF");
});

test("polls retain the same focusable details node and an open snapshot; a new session discards old diagnostics", () => {
  const fields = new Map(), metrics = Array.from({length:5}, () => ({}));
  const card = {querySelector: k => { if (!fields.has(k)) fields.set(k,new EventTarget()); return fields.get(k); },
    querySelectorAll: () => metrics};
  let mounts = 0;
  const render = roverCardRenderer({set innerHTML(value) {mounts++; assert.ok(value.includes("<summary>"));},
    querySelectorAll: () => [card]});
  const robot = {robot_id:"A", session_id:"initial", frame_age_s:.5, health:{status:"waiting_for_tf",last_error:"first failure"}};
  render([robot]);
  const raw = fields.get("pre"), details = fields.get("details");
  assert.match(raw.textContent,/first failure/);
  details.open = true; details.dispatchEvent(new Event("toggle"));
  render([{...robot,frame_age_s:11,health:{status:"rgb_stale",last_error:"second failure"}}]);
  assert.equal(mounts,1); assert.ok(details.open); assert.match(raw.textContent,/first failure/);
  assert.equal(fields.get(".badge").textContent,"Camera stale");
  assert.equal(metrics[0].textContent,"11.0 s");
  details.open = false; details.open = true; details.dispatchEvent(new Event("toggle"));
  assert.match(raw.textContent,/second failure/);
  render([{...robot,session_id:"replacement",health:{status:"receiving"}}]);
  assert.equal(details.open,false); assert.doesNotMatch(raw.textContent,/first failure|second failure/);
  assert.equal(mounts,1);
});

test("a relay probe leaves the healthy DDS stream active and reports which input stalled", () => {
  const health = {status:"depth_stale",camera_transport:"dds_compressed",camera_relay_probing:true};
  const card = healthPresentation({health,frame_age_s:.2});
  assert.equal(card.label,"Depth stale");
  assert.match(card.input,/DDS.*trying SSH/);
});

test("fresh snapshot cannot reset the age of an old JPEG", () => {
  assert.equal(receivedImageAge("281.5", 9000, 1, 8000, 10000), 282.5);
  assert.equal(receivedImageAge("0", 9000, 200, 8000, 10000), 1);
  for (const header of [null, "", " ", "-1", "invalid", "Infinity"]) {
    assert.equal(receivedImageAge(header, 9000, 2, 1000, 10000), 11);
    assert.equal(receivedImageAge(header, 9000, null, 1000, 10000), null);
  }
});

test("live card warns about stale RGB even when JPEG downloads keep succeeding", () => {
  const live = {mode:"live", connected:true, preview:true, available:true, age:280};
  assert.match(frameWarning("rgb", live), /Stale RGB.*280.0 s/);
  assert.match(frameWarning("rgb", {...live,connected:false}), /dashboard disconnected/);
  for (const override of [{mode:"recorded_replay"}, {preview:false}, {available:false}, {age:1}])
    assert.equal(frameWarning("rgb", {...live,...override}), "");
  assert.equal(frameWarning("segments", live), "");
});

test("a stalled Safari image decode cannot block subsequent refreshes", async () => {
  const control = new AbortController();
  let completeLate;
  const old = abortableDecode({decode:() => new Promise(resolve => { completeLate = resolve; })}, control.signal);
  await Promise.resolve();
  control.abort();
  await assert.rejects(old, {name:"AbortError"});
  await abortableDecode({decode: async () => {}}, new AbortController().signal);
  completeLate(); // does not reinstate stale data after the timeout
  await assert.rejects(abortableDecode({decode: () => assert.fail("already expired")}, control.signal), {name:"AbortError"});
  await assert.rejects(abortableDecode({decode: async () => { throw Error("bad JPEG"); }}, new AbortController().signal), /bad JPEG/);
});
