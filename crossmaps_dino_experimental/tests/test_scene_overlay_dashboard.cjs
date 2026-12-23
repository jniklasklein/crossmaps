"use strict";
const test=require("node:test"),assert=require("node:assert/strict");
test("view evidence is camera scoped, never a shared-ID decision",()=>{
 const {viewEvidenceText}=require("../collab_dashboard/scene-overlay.js");
 const rows=[{robot_id:"A",state:"nearer_surface"},{robot_id:"B",state:"compatible_depth"}];
 assert.match(viewEvidenceText(rows,"A"),/nearer depth/);
 assert.doesNotMatch(viewEvidenceText(rows,"A"),/B:/);
 assert.match(viewEvidenceText(rows,"combined"),/ID not measured/);
 assert.match(viewEvidenceText([],"combined"),/no comparable/);
});
const {graphAtState,mapGraph,drawMapGraph}=require("../collab_dashboard/scene-overlay.js");
const st={revision:3,map_generation:"run",robots:[{robot_id:"A",session_id:"a"},{robot_id:"B",session_id:"b"}]};
const geo=(frame,p,more={})=>({frame,mean_observed_center:p,captures:2,units:"m",...more});
const full={schema:"crossmaps_scene_graph_v1",generation:"run",revision:3,sessions:{B:"b",A:"a"},
 nodes:[{id:"x",scope:"shared",members:[],measured_geometry:[geo("local",[7,0,0],{robot_id:"A",session_id:"a"}),geo("confirmed_world",[1,2,3])]},
 {id:"y",scope:"local",members:[],measured_geometry:[geo("confirmed_world",[2,3,4])]},
 {id:"z",scope:"local",members:[],measured_geometry:[geo("local",[0,0,0],{robot_id:"B",session_id:"old"})]}],
 edges:[{type:"co_observed",source:"x",target:"y",capture_count:3},{type:"co_observed",source:"x",target:"z",capture_count:10},
 {type:"same_measured_patch",source:"x",target:"y",capture_count:30}]};
test("confirmed map coordinates only; local geometry never masquerades as world geometry or a new session",()=>{
 assert.ok(graphAtState(full,st));const m=mapGraph(full,st,"combined",true,"x");
 assert.deepEqual(m.nodes.map(n=>n.p),[[1,2,3],[2,3,4]]);assert.equal(m.drawLinks.length,1);assert.equal(m.drawLinks[0].n,3);
 assert.deepEqual(mapGraph(full,st,"A",true).nodes.map(n=>n.p),[[7,0,0]]);
 assert.deepEqual(mapGraph(full,st,"B",true).nodes,[]);assert.deepEqual(mapGraph(full,st,"combined",false).links,[]);
 for(const bad of [{...st,revision:4},{...st,map_generation:"other"},{...st,robots:[]}])
  assert.equal(mapGraph(full,bad,"combined",true).nodes.length,0);
});
test("draw connects witnessed pairs and ignores invisible nodes; selected node is hit-testable",()=>{
 const labels=[];const ctx=new Proxy({measureText:t=>({width:t.length*6}),fillText:t=>labels.push(t)},{get:(o,k)=>o[k]??(()=>{}),set:(o,k,v)=>(o[k]=v,true)});
 const hits=drawMapGraph(ctx,mapGraph(full,st,"combined",true,"x"),[],100,100,p=>p[0]===2?null:[40,30]);
 assert.equal(hits.length,1);assert.equal(hits[0].id,"x");assert.equal(hits[0].selected,true);
 assert.deepEqual(labels,["shared · x"]);
});
