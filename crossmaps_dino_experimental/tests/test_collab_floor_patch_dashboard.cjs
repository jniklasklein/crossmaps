"use strict";
const test=require("node:test"),assert=require("node:assert/strict");
const {floorPatchEvidence}=require("../collab_dashboard/app.js");

test("competing floor fragments stay separate from shared identities and commands",()=>{
  const p={reason:"competing_floor_footprints",robot_ids:["A","B"],local_ids:["floor:1<","floor:2"],capture_pairs:28};
  const html=floorPatchEvidence([p],true);
  assert.match(html,/not shared IDs/);assert.match(html,/28 supporting capture pairs/);
  assert.match(html,/floor:1&lt;/);assert.match(html,/data-floor-patches open/);
  assert.doesNotMatch(html,/data-action/);
  for(const bad of [undefined,{},[],[{...p,capture_pairs:1}],[{...p,robot_ids:["A","A"]}]]){
    assert.equal(floorPatchEvidence(bad),"");
  }
});
