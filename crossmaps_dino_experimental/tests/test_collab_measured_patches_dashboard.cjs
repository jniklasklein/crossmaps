"use strict";
const test=require("node:test"),assert=require("node:assert/strict");
const {patchEvidenceTable}=require("../collab_dashboard/app.js");

test("shared patches show scoped segments, measured witnesses and distinct later captures; never offer entity acceptance",()=>{
  const r={id:"patch-12",endpoints:[{robot_id:"A",segment_id:"1<x>"},{robot_id:"B",segment_id:"1"}],
    witnesses:[{frames:["f1","f2"],support_indices:[[8,11],[3,7]]}],
    reobservations:[{frame:"f3"},{frame:"f3"},{frame:"f4"}]};
  const html=patchEvidenceTable({relations:[r]});
  assert.match(html,/A · 1&lt;x&gt; ↔ B · 1/);
  assert.match(html,/2 measured pairs · f1 ↔ f2/);
  assert.match(html,/2 additional captures/);
  assert.match(html,/parent objects keep their own IDs/);
  assert.doesNotMatch(html,/data-action|<button/);
  assert.match(patchEvidenceTable({relations:[]}),/No separately corroborated/);
});
