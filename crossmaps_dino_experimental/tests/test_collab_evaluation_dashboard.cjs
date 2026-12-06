"use strict";
const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { simulationEvaluationModel, simulationEvaluationContent, evaluationInterval, renderSimulationEvaluation } = require("../collab_dashboard/app.js");

test("scene relations show real capture witnesses and escape source identifiers", () => {
  const { sceneRelationPreview } = require("../collab_dashboard/app.js");
  assert.match(sceneRelationPreview({edges:[]}), /No pair/);
  const markup = sceneRelationPreview({captures:[{id:"ab",robot_id:"<rover>"}],
    edges:[{source:"1",target:"2",capture_count:3,witnesses:["ab","missing"]}]});
  for(const text of ["1 ↔ 2","&lt;rover&gt; · ab",">3<"]) assert.ok(markup.includes(text));
  assert.doesNotMatch(markup, /<rover>|missing/);
});

function snapshot(overrides = {}) {
  return { simulation_evaluation: { enabled: true, schema: 1, status: "ready", reason: "Independent evaluation",
    coverage: { keyframes: 12, associated: 10, missing: 2, truth_age_s: .25 },
    local: [{ robot_id: "rover_a", samples: 6, position_rmse_m: .012, rotation_rmse_deg: .2,
      rpe_translation_rmse_m: .008, rpe_rotation_rmse_deg: .15, rpe_pairs: 5, rpe_interval_s: { min: 7.8, max: 8.4 } }],
    shared: { confirmed: { pairs: 4, translation_rmse_m: .032, rotation_rmse_deg: 1.2 },
      provisional: { pairs: 2, translation_rmse_m: .041, rotation_rmse_deg: 1.8 } },
    optimization: { samples: 8, raw_position_rmse_m: .067, optimized_position_rmse_m: .025,
      raw_rotation_rmse_deg: 2.3, optimized_rotation_rmse_deg: .9 },
    loops: { evaluated: 5, correct: 4, precision: .8, translation_rmse_m: .019, rotation_rmse_deg: .7,
      translation_threshold_m: .1, rotation_threshold_deg: 5, accepted_evaluated: 2, accepted_correct: 2, accepted_precision: 1 },
    notes: ["Ground truth does not enter the graph."], ...overrides } };
}
const content = (s = snapshot(), connected = true) => simulationEvaluationContent(simulationEvaluationModel(s, connected));

test("reports actual and replayed shared IDs separately, including unknown historical IDs",()=>{
  const benchmark={schema:1,scenario_id:"rendezvous_maze_v1",status:"completed",windows:[]};
  const g={native_local:[4,12,9,23],replay_local:[4,12,7,23],native_shared:[2,17,0],
    recorded_shared:null,replay_shared:[3,17,0],native_graph:[1,5,4,19,1,1,13],
    replay_graph:[1,5,5,19,1,2,11],revisit:{eligible:0,recorded:null}};
  const s=snapshot({benchmark,terminal_sample:true,scene_graph_score:g});
  assert.match(content(s),/scene IDs recorded unavailable/);
  assert.match(content(s),/No bilateral return qualified/);
  g.revisit={eligible:5,recorded:{before:2,kept:1,changed:1,lost:0,new:1,neither:2}};
  assert.match(content(s),/1 kept that same ID, 1 switched ID/);
  g.revisit={eligible:1,recorded:{before:0,kept:0,changed:0,lost:0,new:0,neither:1},
    targets:[{name:"Potting crate",a:"retained",b:"no_named_owner",shared:"shared_neither"}]};
  for (const bit of ["retention cannot be measured","Potting crate","Kept a local ID","No scored local owner on return","Not shared on either visit"])
    assert.ok(content(s).includes(bit),bit);
  assert.doesNotMatch(content(s,false),/Atrium return · actual recorded IDs/);
});

test("held-out boundary experiment keeps later evidence and new IDs distinct",()=>{
  const benchmark={schema:1,scenario_id:"rendezvous_maze_v1",status:"completed",windows:[]};
  const prior={furnishing:.23,wall:.4,floor:.62};
  const projective_boundaries={donors:6,held_out:4,eligible:10,regressed:2,scored_furnishings:9,
    iou:{native:prior,earlier_same:prior,earlier_both:prior,all_both:{furnishing:.26,wall:.44,floor:null}}};
  const s=snapshot({terminal_sample:true,benchmark,projective_boundaries});
  for(const text of ["Do later views improve object boundaries?","6 evidence captures; 4 separate test captures",
                     "Earlier views · same rover","Earlier + later views · both rovers","26.0%","44.0%","2 / 9",
                     "create new shared IDs","change the live map"]) {
    assert.ok(content(s).includes(text),text);
  }
  assert.doesNotMatch(content(s,false),/Do later views improve/);
  assert.doesNotMatch(content(snapshot({benchmark,terminal_sample:false,projective_boundaries})),/Do later views improve/);
});

test("dense scene replay keeps wall, floor and duplicate-penalized counts separate from live",()=>{
  const benchmark={schema:1,scenario_id:"rendezvous_maze_v1",status:"completed",windows:[]};
  const row={groups:14,unique:8,counts:{furnishing:[5,9],wall:[2,4],floor:[1,1]}};
  const s=snapshot({terminal_sample:true,benchmark,scene_entity_shadow:{confirmed:row,including_provisional:row}});
  const h=content(s);
  for(const expected of ["Experimental scene identities","Walls recovered","Floors recovered","8 / 14","2 / 4",
                         "do not change live IDs","Including review candidates"]) assert.ok(h.includes(expected));
  assert.doesNotMatch(content(s,false),/8 \/ 14/);
});

test("terminal maze entity scores distinguish zeros, absent denominators, and structural links", () => {
  const benchmark={schema:1,scenario_id:"rendezvous_maze_v1",status:"completed",windows:[]};
  const r={visible_object_views:5,detected_object_views:4,entity_object_views:0,pair_precision:null,pair_recall:0};
  const entity_accuracy={status:"ready",frames:10,identity_source:"terminal",local:{rover_a:r,rover_b:r},
    collaborative:{shared_visible_objects:2,recovered_shared_visible_objects:0,correct_links:0,
      wrong_links:1,structure_only_links:3,unscored_links:2}};
  const s=snapshot({terminal_sample:true,benchmark,entity_accuracy});
  const html=content(s);
  for(const text of ["4 / 5","0 / 5","— / 0.0%","0 / 2 jointly visible objects recovered","0 correct, 1 wrong, 3 structure-only, 2 unknown",
                     "10 capture-time poses","not dense mask IoU"]) assert.ok(html.includes(text),text);
  assert.doesNotMatch(content(s,false),/0 \/ 2 jointly visible objects recovered/);
  assert.doesNotMatch(content(snapshot({benchmark:{...benchmark,scenario_id:"twin_rooms_v1"},entity_accuracy})),/mapped entities represent/);
  assert.match(content(snapshot({benchmark})),/Scored at route completion/);
  assert.match(content(snapshot({terminal_sample:true,benchmark})),/No scored object report available/);
  assert.match(content(snapshot({terminal_sample:true,benchmark,entity_accuracy:{status:"unavailable",reason:"<wrong sample>"}})),/&lt;wrong sample&gt;/);
  assert.doesNotMatch(html, /Still proposed at route completion/);
  assert.doesNotMatch(html, /Actual shared IDs at route end/);
  entity_accuracy.physical_terminal={counts:{furnishing:[20,48],wall:[5,17],floor:[1,1]},
    effective_links:34,wrong_links:0,unscored_links:1,mixed_endpoint_links:0,excess_confirmed_ids:5};
  const actual=content(s);
  for(const t of ["Actual shared IDs at route end","20 / 48","5 / 17","5 extra shared IDs","not mean it was labeled in every camera view"])
    assert.ok(actual.includes(t),t);
  assert.doesNotMatch(content(s,false),/Actual shared IDs at route end/);
  entity_accuracy.physical_terminal.furnishing_misses={no_bilateral_segment:6,no_bilateral_owner:4,no_repeated_owner:4,repeated_unlinked:14};
  assert.match(content(s),/14 had repeated local IDs on both rovers/);
  assert.doesNotMatch(content(s),/Measured part matches · experiment only/);
  entity_accuracy.measured_part_shadow={native:20,visible:48,additional:8,clean_additional:7,union:28,proposals:12,redundant:2,spill:2,unscored:2};
  assert.match(content(s),/28 \/ 48 with either kind of evidence/);
  assert.match(content(s),/does not merge objects or change camera colors/);
  entity_accuracy.physical_terminal.camera_masks={recovered:{furnishing:18,wall:3,floor:1},wrong:0,unscored:4};
  assert.match(content(s),/Independent camera-mask check/);
  assert.match(content(s),/Objects 18 \/ 48/);
  assert.match(content(s),/Do not add the two counts/);
  entity_accuracy.collaborative.current_proposals={correct:2,wrong:0,structure_only:1,unscored:1};
  assert.match(content(snapshot({terminal_sample:true,benchmark,entity_accuracy})),/2 same object, 0 different, 1 structure-only, 1 unknown/);
  const shadow={correct_links:2,wrong_links:0,correct_pairs:5,predicted_same_pairs:6,true_same_pairs:8};
  entity_accuracy.part_shadow={baseline:shadow,guarded:{...shadow,wrong_links:1}};
  assert.doesNotMatch(content(snapshot({terminal_sample:true,benchmark,entity_accuracy})),/Match the parts both rovers saw/);
  const linkRow={recovered_shared_visible_objects:1,shared_visible_objects:2,wrong_links:0,
    structure_only_links:0,unscored_links:0,spill_links:1};
  entity_accuracy.part_link_shadow=Object.fromEntries(["baseline","symmetric","anchor","additive"].map(k=>[k,linkRow]));
  const linkHtml=content(snapshot({terminal_sample:true,benchmark,entity_accuracy}));
  for (const t of ["Match the parts both rovers saw · replay only","Keep existing links, add unclaimed part matches","Links with mixed witness points","1 / 2"]) assert.ok(linkHtml.includes(t),t);
  entity_accuracy.part_reviews={supported_count:1,parent_basis:"route_end",items:[{parents_linked:false,members:[
    {robot_id:"A",local_segment_id:"<x>"},{robot_id:"B",local_segment_id:"9"}]}]};
  const cardMarkup=content(snapshot({terminal_sample:true,benchmark,entity_accuracy}));
  assert.match(cardMarkup,/A · part &lt;x&gt; ↔ B · part 9 · parents separate/);
  assert.match(content(snapshot({terminal_sample:true,benchmark,entity_accuracy})),/With guarded part grouping: 5 \/ 6 predicted same-object pairs correct \(8 true pairs\); 2 correct \/ 1 wrong/);
});

test("maze identifies three different stops, pending phases and scan-local pose arm", () => {
  const names=["reading_nook","pump_gallery","tile_atrium"];
  const phases=[{id:"start",kind:"separate_start"}, ...names.map(id=>({id,kind:"rendezvous",place_id:id}))];
  const html=content(snapshot({benchmark:{schema:1,scenario_id:"rendezvous_maze_v1",status:"dwelling",
    experiment:{local_pose:"scan",alignment_mode:"shadow"},planned_phases:phases,windows:[{...phases[0],status:"closed"}]}}));
  for (const t of ["Rendezvous maze benchmark","Laser SLAM + wheel odometry","Local-only trial","negative control","not reached",...names]) assert.ok(html.includes(t),t);
  assert.doesNotMatch(html,/Twin-room|vs earlier rendezvous/);
});

test("benchmark distinguishes unobserved candidates from fast matches and wrong automatic constraints", () => {
  const benchmark = {schema:1, status:"dwelling", appearance:"distinct", phase_id:"<untrusted>",
    experiment:{retrieval_mode:"geometry", noise_seed:2026}, complete_telemetry:false,
    windows:[{id:"twins", kind:"alias_negative", status:"open", retained_captures:{rover_a:2,rover_b:1},
      counts:{proposed:3, checked:2, verified:0, wrong_auto_accepted:0},first_wall_s:{proposed:.125, verified:null}}]};
  const html=content(snapshot({benchmark}));
  for(const text of ["Different rooms · negative control","125 ms","geometry retrieval","not zero","Incomplete telemetry","&lt;untrusted&gt;"])
    assert.ok(html.includes(text),text);
  assert.doesNotMatch(content(snapshot({benchmark}),false),/125 ms|<untrusted>/);
  assert.doesNotMatch(content(),/Twin-room benchmark/);
});

test("physical snapshots and disabled evaluation hide the entire panel", () => {
  assert.equal(simulationEvaluationModel({}), null);
  assert.equal(simulationEvaluationModel({ simulation_evaluation: null }), null);
  assert.equal(simulationEvaluationModel(snapshot({ enabled: false })), null);
  const panel = {}, body = {};
  renderSimulationEvaluation(panel, body, snapshot()); assert.equal(panel.hidden, false);
  renderSimulationEvaluation(panel, body, {}); assert.equal(panel.hidden, true); assert.equal(body.innerHTML, "");
});

test("a closed meeting with an absent rover capture is not a matcher miss", () => {
  const render = (status, retained_captures) => content(snapshot({benchmark:{schema:1, status:"completed",
    windows:[{id:"pump", kind:"rendezvous", status, retained_captures, counts:{verified:0}}]}}));
  assert.match(render("closed", {rover_a:0,rover_b:3}), /Not testable: no retained capture from A\./);
  assert.doesNotMatch(render("open", {rover_a:0,rover_b:2}), /Not testable/);
  assert.doesNotMatch(render("closed", {rover_a:1,rover_b:3}), /Not testable/);
  assert.doesNotMatch(render("closed", {}), /Not testable/);
});

test("routing control and false verification are visible without implying a false merge", () => {
  const html = content(snapshot({benchmark:{schema:1,scenario_id:"rendezvous_maze_v1",status:"completed",
    experiment:{route_variant:"parallel-view"}, overall:{counts:{proposed:982,checked:226,verified:1,
      correct_verified:0,wrong_verified:1,unscored_verified:0,correct_auto_accepted:0,wrong_auto_accepted:0,unscored_auto_accepted:0}}}}));
  for (const label of ["Side-by-side views","226 checked","0 correct / 1 incorrect / 0 unscored against ground truth",
    "0 correct / 0 incorrect / 0 unscored automatic constraints"]) assert.ok(html.includes(label), label);
});

test("a correct verification, a revisit, and a correct accepted transform are distinct milestones", () => {
  const benchmark = {schema:1, status:"completed", appearance:"distinct", protocol_clean:false,
    windows:[{id:"first",kind:"rendezvous",first_wall_s:{verified:1,correct_verified:7}},
      {id:"return",kind:"rendezvous",revisit_prior_rendezvous:{counts:{proposed:4,verified:2},
        first_wall_s:{correct_verified:2.5,correct_auto_accepted:null}}}]};
  const html=content(snapshot({benchmark}));
  for(const note of ["First GT-correct: 7.0 s","first GT-correct verification: 2.5 s",
    "first correct automatic constraint: —","Operator intervention","small candidate pool"])
    assert.ok(html.includes(note), note);
});

test("available metrics have explicit units, counts, capture association and distinct states", () => {
  const html = content();
  for (const text of ["250 ms", "10 / 12", "Missing truth: 2", "0.032 m / 1.20 °", "0.041 m / 1.80 °", "Confirmed", "Provisional", "0.067 m", "0.025 m", "80.0%", "4 / 5 within tolerance", "0.10 m", "5.0°", "Accepted only", "100.0%", "2 / 2 within tolerance"])
    assert.ok(html.includes(text), text);
});

test("local anchored error and variable-interval RPE are not called fitted ATE or simultaneous robot error", () => {
  const html = content();
  for (const text of ["First-pose anchored RMSE", "7.8–8.4 s", "5 pairs", "not a simultaneous live robot-position measurement", "not a controlled PGO on/off experiment", "not fixed time intervals", "Turn yaw error RMSE"])
    assert.ok(html.includes(text), text);
  assert.equal(evaluationInterval(null), "interval unavailable");
  assert.equal(evaluationInterval({ min: 0, max: 8 }), "interval unavailable");
  assert.equal(evaluationInterval({ min: 9, max: 8 }), "interval unavailable");
});

test("missing sample populations cannot display fabricated zero error or zero precision", () => {
  const html = content(snapshot({ local: [{robot_id: "rover_a", samples: 0, position_rmse_m: 0, rotation_rmse_deg: 0}],
    shared: { confirmed: { pairs: 0, translation_rmse_m: 0, rotation_rmse_deg: 0 } },
    optimization: { samples: 0, raw_position_rmse_m: 0, optimized_position_rmse_m: 0 },
    loops: { evaluated: 0, correct: 0, precision: 0, translation_rmse_m: 0, rotation_rmse_deg: 0 } }));
  assert.match(html, /Unavailable/); assert.doesNotMatch(html, /0\.000 m|0\.00 °|0\.0%/);
});

test("measured zero error remains a legitimate measurement when samples exist", () => {
  const html = content(snapshot({ shared: { confirmed: { pairs: 2, translation_rmse_m: 0, rotation_rmse_deg: 0 } } }));
  assert.match(html, /0\.000 m \/ 0\.00 °/);
});

test("stale, invalid, waiting and disconnected states suppress live metric values", () => {
  for (const status of ["stale", "invalid", "waiting"]) {
    const html = content(snapshot({ status, reason: "No capture coverage" }));
    assert.match(html, /No capture coverage/); assert.match(html, /Unavailable/);
    assert.doesNotMatch(html, /0\.032 m|0\.025 m|80\.0%/);
  }
  const disconnected = content(snapshot(), false);
  assert.match(disconnected, /Coordinator disconnected/); assert.doesNotMatch(disconnected, /0\.032 m|80\.0%/);
  assert.match(content(snapshot({schema: 2})), /Unsupported evaluation schema/);
});

test("nonfinite, negative and malformed measurements are unavailable, not formatted into evidence", () => {
  const html = content(snapshot({ local: [{robot_id:"rover_a",samples:2,position_rmse_m:NaN,rotation_rmse_deg:-1}],
    loops: {evaluated:2,precision:1.5}, shared: {confirmed:{pairs:2,translation_rmse_m:Infinity,rotation_rmse_deg:-2}} }));
  assert.doesNotMatch(html, /NaN|Infinity|150\.0%|-1\.00|-2\.00/);
  assert.match(html, /Unavailable/);
});

test("all external IDs, reasons and notes are escaped", () => {
  const html = content(snapshot({reason:'<img src=x onerror="bad">',notes:["<script>bad</script>"],local:[{robot_id:'<iframe>',samples:1}]}));
  assert.doesNotMatch(html, /<img|<script|<iframe/);
  assert.match(html, /&lt;img/); assert.match(html, /&lt;script/); assert.match(html, /&lt;iframe/);
});

test("limitations explicitly exclude unmeasured IoU, recall and single-rover SLAM closures", () => {
  const html = content();
  for (const text of ["Not yet measured", "observed-surface IoU / F-score", "loop-detection recall", "SLAM Toolbox", "Sparse-map overlap alone is not localization accuracy"])
    assert.ok(html.includes(text), text);
});

test("simulation panel is hidden initially and has a ground-truth isolation label", () => {
  const html = fs.readFileSync(path.join(__dirname, "../collab_dashboard/index.html"), "utf8");
  assert.match(html, /id="simulation-evaluation"[^>]*hidden/);
  assert.match(html, /Truth never feeds mapping/);
  assert.match(html, /id="evaluation-heading"/);
  const css = fs.readFileSync(path.join(__dirname, "../collab_dashboard/styles.css"), "utf8");
  assert.match(css, /evaluation-status[^}]*min-height/);
  assert.match(css, /evaluation-table-wrap\{overflow-x:auto/);
});

test("recorded reports show captured time and historical truth age, never a live connection", () => {
  const captured = Date.parse("2026-11-24T12:30:00Z") / 1000;
  const data = snapshot({recorded: true, updated_unix: captured});
  const html = content(data);
  assert.match(html, /Recorded evaluation/);
  assert.match(html, /Snapshot captured: 2026-11-24T12:30:00\.000Z/);
  assert.match(html, /Saved measurements, not a live ground-truth connection/);
  assert.match(html, /Truth age at recording: 250 ms/);
  assert.match(html, /0\.032 m \/ 1\.20 °/); // Valid recorded metrics remain inspectable.
  assert.doesNotMatch(html, /Ground truth connected|>Truth age:/);
  assert.match(content({...snapshot({updated_unix: captured}),mode:"recorded_replay"}), /Recorded evaluation/);
  assert.match(content(snapshot({recorded:true,updated_unix:Infinity})), /Snapshot captured: time unavailable/);
  const offline = content(data, false);
  assert.match(offline, /Recorded evaluation · unavailable/);
  assert.match(offline, /Truth age at recording/);
  assert.doesNotMatch(offline, /Ground truth connected|0\.032 m/);
});

test("frozen terminal results in a live dashboard are not live truth", () => {
  const html=content(snapshot({terminal_sample:true}));
  assert.match(html,/Frozen trial evaluation/); assert.match(html,/Truth age at trial end/);
  assert.doesNotMatch(html,/Ground truth connected/);
});

test("a zero discrimination score is not missing, and offline probe warnings are escaped", () => {
  const benchmark={schema:1,status:"completed",separation:{status:"ready",scores:{
    multicue:{auc:0,aliases:{n:12,median:.995},shared_views:{n:24,median:.987}},
    geometry:{auc:null,aliases:{n:0},shared_views:{n:0}}},warnings:["<sampled>"]}};
  const html=content(snapshot({benchmark}));
  for(const s of ["Separation AUROC","0.995 (12)","0.987 (24)",">0.000<","&lt;sampled&gt;"]) assert.ok(html.includes(s),s);
  assert.doesNotMatch(content(snapshot({benchmark}),false),/0\.995|Separation AUROC/);
  assert.match(content(snapshot({benchmark:{...benchmark,separation:{status:"unavailable",reason:"unclean"}}})),/separation unavailable: unclean/);
});
