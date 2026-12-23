"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const {indexTree,associate,trace,fromLink,reason,stageOf,Preview} = require("../collab_dashboard/inspect-groups.js");

const J={a:"1",b:"2",c:"3",d:"mask:m",x:null,y:null};
const D={...J,d:"3"}, F={...D,b:"1"}, O={...F,c:"1",d:"1"};
const tree={owners:{J,D,F,O},aux:["d"],links:[
  {a:"d",b:"c",kind:"duplicate",overlap:.87,dino:.793},
  {a:"a",b:"b",kind:"plane",offset_m:.017,angle_deg:1.021,dino:.95},
  {a:"a",b:"c",kind:"object",gap_m:.044,dino:.87}
]};
const view=i=>indexTree(Object.keys(J).map(id=>({id})),tree,i);
test("offline alias checks distinguish class agreement from physical identity",()=>{
  const {verdict}=require("../collab_dashboard/inspect-groups.js");
  assert.equal(verdict({}),"");
  assert.equal(verdict({reference:{source:"class",label:"agree",left:9,right:9}}),"Same class: 9");
  assert.equal(verdict({reference:{source:"instance",label:"disagree",left:"r/pot",right:"r/crate"}}),"Instance conflict: pot ≠ crate");
  assert.equal(verdict({reference:{source:"instance",label:"unknown"}}),"Unresolved instance");
});
test("each layer keeps observations, deduplicates aliases and preserves distinct unassigned rows",()=>{
  assert.equal(stageOf.K,"J");
  assert.equal(stageOf.T,"D");
  assert.equal(stageOf.L,"F");
  assert.equal(stageOf.H,"O");
  assert.equal(stageOf.I,"J");
  assert.equal(stageOf.Y,"J");
  assert.equal(stageOf.N,"O");
  assert.equal(stageOf.B,"O");
  for(const arm of ["HG","HD","GC","GD"])assert.equal(stageOf[arm],"O");
  const v=view(0);
  assert.deepEqual(v.counts,{J:6,D:5,F:4,O:3});
  assert.equal(v.rows.length,6);
  assert.equal(v.changed.length,1);
  assert.equal(v.byId.get("d").aux,true);
  assert.notEqual(v.byId.get("d").stages.J,v.byId.get("c").stages.J);
  assert.equal(v.byId.get("d").stages.D,v.byId.get("c").stages.D);
  assert.notEqual(v.byId.get("b").stages.F,v.byId.get("c").stages.F);
  assert.equal(v.byId.get("d").stages.O,v.byId.get("b").stages.O);
  assert.deepEqual(v.byId.get("a").stages.F.links,[tree.links[1]]);
  assert.deepEqual(v.byId.get("a").stages.O.links,tree.links);
  assert.match(reason(tree.links[0],v.byId),/87% overlap/);
  assert.match(reason(tree.links[1],v.byId),/0.95.*1.0°.*17 mm/);
  assert.match(reason(tree.links[2],v.byId),/4.4 cm gap/);
});
test("hovering an unpaired piece uses only graph correspondences to trace its parent",()=>{
  const views=[view(0),view(1)];
  assert.deepEqual(trace(views,null),[null,null]);
  assert.equal(trace(views,"local:0:1")[1],null);
  const links={pairs:[{sides:[{part:"c"},{part:"a"}]}],
               locals:[{side:0,id:"d",key:"local:0:2"}]};
  associate(views,links);
  const before=JSON.stringify(links);
  assert.deepEqual(trace(views,"local:0:2"),[views[0].changed[0],views[1].changed[0]]);
  assert.deepEqual(trace(views,"0:1"),[views[0].changed[0],views[1].changed[0]]);
  assert.equal(JSON.stringify(links),before);
});
test("multiple peer groups are not combined or arbitrarily resolved",()=>{
  const views=[view(0),view(1)];
  associate(views,{pairs:[{sides:[{part:"b"},{part:"a"}]},{sides:[{part:"c"},{part:"x"}]}]});
  assert.equal(trace(views,"local:0:0")[1],null);
  assert.equal(trace(views,"0:0")[1],views[1].changed[0]);
  assert.equal(trace(views,"1:0")[1],views[1].byId.get("x").stages.O);
});
test("a link can pin a query part without mistaking a mask or another camera's part for it",()=>{
  const owners={"capture:22":"a","capture:mask:22":"mask:m"};
  const side=i=>indexTree(Object.keys(owners).map(id=>({id})),
    {owners:{J:owners,D:owners,F:owners,O:owners},links:[],aux:["capture:mask:22"]},i);
  const views=[side(0),side(1)];
  assert.equal(fromLink(views,"0:22"),views[0].rows[0]);
  assert.equal(fromLink(views,"1:M22"),views[1].rows[1]);
  assert.equal(fromLink(views,"1:capture:22"),views[1].rows[0]);
  assert.equal(fromLink(views,"0:99"),null);
  assert.equal(fromLink(views,null),null);
});

test("stage preview retains a deep-linked pin and actual pairs but recolours their members in both views",t=>{
  const element=()=>({
    children:[],attributes:{},style:{setProperty(){}},classList:{toggle(){}},
    append(child){this.children.push(child);},replaceChildren(){this.children=[];},
    querySelector(){return null;},setAttribute(key,value){this.attributes[key]=value;}
  });
  const els=new Map();
  const byId=id=>{if(!els.has(id))els.set(id,element());return els.get(id);};
  global.document={getElementById:byId,createElement:element};
  global.InspectionCloud=require("../collab_dashboard/inspection-cloud.js");
  t.after(()=>{delete global.document;delete global.InspectionCloud;});
  for(const value of ["J","D","F","O"])byId("stages").append({...element(),value});
  const parts=[0,1].map(()=>Object.keys(J).map(id=>({id,uv:[[.3,.5]],points:[[1,0,2]]})));
  const images=parts.map(()=>({width:200,height:200}));
  const pair={parts,trees:[tree,tree]};
  const data={pairs:[{sides:[{part:"b"},{part:"a"}]}]};
  const graph={data,model:{},viewer:{graph(){}},select(k){this.selected=k;}};
  const preview=new Preview(pair,images,"O",graph,()=>preview.update());
  preview.restore("J","0:b");
  preview.update();
  assert.equal(preview.pinned(),"0:b");
  assert.match(byId("query-links").textContent,/E2 \[Pb↔#1\]/);
  assert.equal(graph.model.companions.size,8);
  assert.equal(new Set(graph.model.companions.values()).size>2,true);
  byId("stages").children[3].onclick();
  assert.equal(preview.pinned(),"0:b");
  assert.equal(new Set(graph.model.companions.values()).size,2);
  assert.match(byId("query-links").textContent,/Object Pa \+ Pc/);
  assert.match(byId("peer-links").textContent,/Pa↔#1/);
  assert.equal(graph.data.pairs.length,1);
});
