"use strict";
const test=require("node:test"),assert=require("node:assert/strict");
const {presentSharedIdentityCounts:stats}=require("../collab_dashboard/app.js");

test("dashboard shows current map distinct IDs and does not invent counts from proposal cards",()=>{
  const state={mode:"live",shared_identity_counts:{confirmed_ids:1,source_local_ids:3,participating_rovers:2},
    entity_links:[{state:"proposed"},{state:"accepted"}]};
  assert.deepEqual(stats(state,true).values,["1","3","2"]);
  assert.match(stats(state,true).context,/Live map/);assert.match(stats({...state,mode:"recorded_replay"},true).context,/Recorded map/);
  assert.match(stats({...state,mode:"synthetic_demo"},true).context,/Synthetic demo/);
  assert.deepEqual(stats(state,false).values,["—","—","—"]);
  assert.deepEqual(stats({mode:"live",entity_links:state.entity_links},true).values,["—","—","—"]);
  assert.deepEqual(stats({shared_identity_counts:{confirmed_ids:0,source_local_ids:0,participating_rovers:0}},true).values,["0","0","0"]);
});
