"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const graph = require("../collab_dashboard/inspect-graph.js");
const cloud = require("../collab_dashboard/inspection-cloud.js");

const T = x=>[[1,0,0,x],[0,1,0,0],[0,0,1,0],[0,0,0,1]];
const side = {center:[2,0,3],points:[[1,0,3],[3,0,3],[2,1,3]],uv:[[.1,.2],[.3,.2],[.2,.4]]};
const pair = {sides:[side,side],affinity:.6};
const data = {transforms:{proposal:[T(4),T(5)],team:[T(1),T(2)]},
  pairs:[pair,pair],edges:[{a:0,b:1,weight:.1}],locals:[{...side,key:"local:1:0",side:1}]};

test("team view repositions both outlines without changing the original graph",()=>{
  const a=graph.geometry(data,"proposal"), b=graph.geometry(data,"team");
  assert.deepEqual(a.edges,b.edges);
  assert.deepEqual(a.nodes.map(n=>n.points[0][0]),[5,6,5,6,6]);
  assert.deepEqual(b.nodes.map(n=>n.points[0][0]),[2,3,2,3,3]);
  assert.deepEqual(b.nodes[0].position,[3,0,3]);
  assert.equal(a.edges.filter(e=>e.kind==="spatial").length,2);
  assert.equal(a.edges.filter(e=>e.kind==="match").length,2);
  assert.equal(a.edges.some(e=>[e.a,e.b].includes("local:1:0")),false);
  assert.equal(graph.geometry(data,"pair"),null);
});

test("hovering a peer surface identifies its partner; local-only parts have no edge",t=>{
  global.InspectionCloud=cloud;
  t.after(()=>delete global.InspectionCloud);
  const projected=graph.projections([pair],1,1000,500);
  assert.equal(cloud.pickSurface(projected,200,130),"0:1");
  assert.equal(cloud.pickSurface(projected,800,400),null);
  const partial=graph.geometry({...data,pairs:[],edges:[]},"team");
  assert.deepEqual(partial.edges,[]);
  assert.equal(partial.nodes[0].local,true);
});

const owned=(owner)=>({...side,owner:"entity:scene:"+owner});
const parts={...data,ranked:true,pairs:[
  {...pair,sides:[owned(3),owned(5)],shared:true,legacy:true,vote:.35},
  {...pair,sides:[owned(3),owned(6)],shared:true,legacy:false,vote:.25},
  {...pair,sides:[owned(4),owned(7)],shared:false,legacy:false,vote:.1,expanded:true},
  {...pair,sides:[owned(8),owned(9)],shared:false,legacy:false,vote:0}
],edges:[{a:0,b:2,weight:.1},{a:1,b:2,weight:.05}]};

test("filtering displayed pairs preserves numbers, vote weights and original edge scales",()=>{
  const all=graph.geometry(parts,"proposal"), extra=graph.geometry(parts,"team","extra");
  assert.deepEqual(extra.nodes.filter(n=>!n.local).map(n=>n.label),["2","2","3","3","4","4"]);
  assert.deepEqual(extra.edges,all.edges.filter(e=>![e.a,e.b].some(k=>k.startsWith("0:"))));
  assert.deepEqual(extra.edges.filter(e=>e.kind==="match").map(e=>e.weight),[.25,.1,0]);
  assert.equal(extra.nodes.filter(n=>n.local).length,1);
  assert.deepEqual(graph.geometry(parts,"proposal","shared").edges.map(e=>e.kind),["match","match"]);
  const zero=graph.geometry(parts,"proposal","zero");
  assert.deepEqual(zero.nodes.filter(n=>n.zero&&n.extra).map(n=>n.label),["4","4"]);
  assert.equal(zero.edges[0].weight,0);
});

test("pair details distinguish affinity, shared vote and diagnostic weights",()=>{
  assert.match(graph.describeVote(parts,0),/Affinity 0.600 → weight 0.350 · query E3 shares its cap with #2/);
  assert.match(graph.describeVote(parts,1),/Extra at this placement.*E3 shares its cap with #1/);
  assert.match(graph.describeVote({...parts,ranked:false},2),/post-fit weight 0.100.*outside the old size range/);
});

const independent={...parts,edges:[],
  prior_pairs:[["q:1","peer:5"],["q:2","other:6"],["q:3","peer:7"]],
  pairs:parts.pairs.slice(0,3).map((p,i)=>({...p,legacy:i<2,expanded:i===2,coverage:.8,appearance:.9,
    sides:[{...p.sides[0],part:"q:"+(i+1)},{...p.sides[1],part:"peer:"+(i+5)}]}))};

test("parts-first badges compare full part IDs, separate from compactness and parent voting",()=>{
  const d=graph.discovery(independent,"Objects");
  assert.deepEqual(d.removed,[["q:2","other:6"]]);
  assert.deepEqual(d.pairs.map(p=>p.added),[false,true,false]);
  const ids=scope=>graph.geometry(d,"proposal",scope).nodes.filter(n=>!n.local&&n.side===0).map(n=>n.label);
  assert.deepEqual(ids("added"),["2"]);
  assert.deepEqual(ids("compact"),["1","2"]);
  assert.deepEqual(ids("expanded"),["3"]);
  assert.deepEqual(ids("shared"),["1","2"]);
  const m=graph.geometry(d,"team");
  assert.deepEqual(m.nodes.filter(n=>n.extra).map(n=>n.label),["2","2"]);
  assert.deepEqual(m.edges.map(e=>e.weight),[.35,.25,.1]);
  assert.match(graph.describeVote(d,1),/Compact.*New vs. Objects.*E3 shares its cap with #1 \(combined 0.600\)/);
  assert.match(graph.describeVote(d,2),/Expanded · mutual preference/);
  assert.doesNotMatch(graph.describeVote(d,2),/New|Extra/);
  const singleton={...d.pairs[2],sides:[{owner:"part:8"},{owner:"entity:99"}]};
  assert.match(graph.describeVote({...d,pairs:[singleton]},0),/Reduced weight: untracked query/);
  assert.equal(independent.pairs[1].added,undefined);
});
test("absence of a comparison and a verified empty comparison are distinct",()=>{
  const none=graph.discovery({...independent,prior_pairs:undefined},"Part matches");
  assert.equal(none.removed,null);
  assert.equal(graph.geometry(none,"team").nodes.some(n=>n.extra),false);
  const empty=graph.discovery({...independent,prior_pairs:[]},"Part matches");
  assert.equal(empty.pairs.every(p=>p.added),true);
  const missing=graph.discovery({...independent,pairs:[]},"Objects");
  assert.deepEqual(missing.removed,independent.prior_pairs);
});

function graphUI(t){
  const el=()=>({
    children:[],style:{setProperty(){}},classList:{add(){},toggle(){}},setAttribute(k,v){this[k]=v;},
    append(child){this.children.push(child);},replaceChildren(){this.children=[];this.textContent="";},
    querySelectorAll(){return this.children.filter(b=>b.value);}
  });
  const nodes={}, byId=id=>nodes[id]??=el();
  global.document={getElementById:byId,createElement:el};
  global.InspectionCloud=cloud;
  t.after(()=>{delete global.document;delete global.InspectionCloud;});
  const overlay=new graph.Overlay({graph(){}},()=>{});
  const images=[side,side].map(()=>({width:200,height:200}));
  return {byId,overlay,images};
}

test("post-fit comparison lists removed pairs separately and clears on return to E31",t=>{
  const {byId,overlay,images}=graphUI(t);
  const d={...independent,ranked:false,reason:"first_choice",eligible:[],transforms:{pair:[T(4),T(5)]}};
  overlay.clear();
  overlay.load(d,images,[[],[]],true,true,"Objects");
  assert.match(byId("graph-heading").textContent,/Post-fit only/);
  assert.match(byId("pair-change").textContent,/Objects · 2 kept · 1 new · 1 removed/);
  assert.equal(byId("pair-change").children[0].textContent,"Removed: P2 ↔ P6");
  assert.deepEqual(byId("pair-list").children.map(b=>b.textContent),["1","2+","3"]);
  byId("pair-scope").children.find(b=>b.value==="added").onclick();
  assert.deepEqual(byId("pair-list").children.map(b=>b.hidden),[true,false,true]);
  byId("pair-list").children[1].onclick();
  assert.match(byId("vote-info").textContent,/post-fit weight 0.250.*combined 0.600/);
  overlay.clear();
  overlay.load(d,images,[[],[]],true);
  assert.equal(byId("pair-change").hidden,true);
  assert.deepEqual(byId("pair-list").children.map(b=>b.textContent),["1","2","3+"]);
  assert.match(byId("graph-count").textContent,/E30 2 → E31 3/);
});

const [a,b,c]=independent.pairs;
const swapped=(a,b)=>({...a,sides:[a.sides[0],b.sides[1]]});
const greedyPairs=independent.pairs.map(p=>p.sides.map(s=>s.part));
const assignments={
  N:{pairs:[a,b,c],edges:[],score:.30,prior_pairs:independent.prior_pairs},
  HG:{pairs:[c,swapped(a,b),swapped(b,a)],edges:[],score:.32,prior_pairs:greedyPairs},
  GC:{pairs:[c,b],edges:[],score:.28,prior_pairs:greedyPairs}
};
test("same-pose differences use ordered part IDs, including losses, gains and namespace changes",()=>{
  assert.deepEqual(graph.changes(assignments),[
    ["q:1",{N:"peer:5",HG:"peer:6"}],
    ["q:2",{N:"peer:6",HG:"peer:5",GC:"peer:6"}]
  ]);
  assert.deepEqual(graph.changes({...assignments,HG:{pairs:[c,b,a]},GC:{pairs:[b,a,c]}}),[]);
  const alt={...a,sides:[a.sides[0],{...a.sides[1],part:"other:5"}]};
  assert.deepEqual(graph.changes({N:{pairs:[]},HG:{pairs:[a]},GC:{pairs:[alt]}}),
    [["q:1",{HG:"peer:5",GC:"other:5"}]]);
});
test("previewing an alternative replaces the graph but preserves camera placement, history and ranking",()=>{
  const trace={...independent,assignments,scores:[{id:"peer-frame",support:.3}],score:.3};
  const hg=graph.preview(trace,"N","HG");
  assert.equal(hg.actual,"N");
  assert.equal(hg.rule,"HG");
  assert.equal(hg.score,.32);
  assert.equal(hg.transforms,trace.transforms);
  assert.equal(hg.scores,trace.scores);
  assert.equal(trace.score,.3);
  assert.deepEqual(graph.discovery(hg,"Greedy").removed,[["q:1","peer:5"],["q:2","peer:6"]]);
  assert.equal(graph.preview(trace,"N","N").prior_pairs,independent.prior_pairs);
  assert.equal(graph.preview(hg,"HG","N").prior_pairs,independent.prior_pairs);
});
test("matrix cells point to the query part, not a row number, and post-fit previews remain labelled",t=>{
  const {byId,overlay,images}=graphUI(t);
  const trace={...independent,assignments,ranked:false,reason:"first_choice",eligible:[],transforms:{pair:[T(4),T(5)]}};
  let pin;
  graph.comparison(trace,"N","GC",(report,query)=>{
    overlay.clear();
    overlay.load(report,images,[[],[]],true,true,report.rule==="N"?"Objects":"Greedy");
    pin=query;
  });
  const rows=byId("assignment-table").children;
  assert.equal(rows.length,4);
  assert.equal(rows[2].children[3].textContent,"—");
  assert.equal(rows[0].children[3].children[0]["aria-pressed"],"true");
  assert.match(byId("graph-heading").textContent,/Post-fit only.*Graph-consistent preview only/);
  rows[2].children[2].children[0].onclick();
  assert.equal(pin,"q:1");
  assert.match(byId("graph-heading").textContent,/Post-fit only.*Hungarian preview only/);
  assert.deepEqual(byId("pair-list").children.map(b=>b.textContent),["1","2+","3+"]);
  assert.match(byId("pair-change").textContent,/Greedy · 1 kept · 2 new · 2 removed/);
  rows[0].children[1].children[0].onclick();
  assert.match(byId("graph-heading").textContent,/Post-fit only.*Not used for selection · Greedy$/);
  assert.match(byId("pair-change").textContent,/Objects · 2 kept · 1 new · 1 removed/);
});
