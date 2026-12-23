"use strict";
const test=require("node:test");
const assert=require("node:assert/strict");
const {bestCheck,graphKey,install,entityControls}=require("../collab_dashboard/inspect-search.js");

test("open a check containing the exact capture; prefer corroborated, then possible layout checks",()=>{
  const events=[
    {q:0,t:1,state:"failed",order:1},
    {q:1,t:2,state:"later",order:1},
    {q:3,t:1,state:"confirmed",order:0},
    {q:4,t:1,state:"confirmed",order:1}
  ];
  assert.deepEqual(bestCheck(events,0),{index:0,side:0});
  assert.deepEqual(bestCheck(events,1),{index:3,side:1});
  assert.deepEqual(bestCheck(events,2),{index:1,side:1});
  assert.equal(bestCheck(events,9),null);
  assert.equal(bestCheck([],0),null);
});

test("pin only a full part ID on the correct side, whether paired or local",()=>{
  const graph={pairs:[{sides:[{part:"q:7"},{part:"p:4"}]}],
    locals:[{side:1,id:"p:7",key:"local:1:0"}]};
  assert.equal(graphKey(graph,0,"q:7"),"0:0");
  assert.equal(graphKey(graph,1,"p:4"),"0:1");
  assert.equal(graphKey(graph,1,"p:7"),"local:1:0");
  assert.equal(graphKey(graph,1,"q:7"),null);
  assert.equal(graphKey(graph,0,"p:7"),null);
  assert.equal(graphKey(null,0,"q:7"),null);
});

const state={_dashboard:{command_token:"local-auth"}};
const hit={frame:4,part:"local:11",owner:null,score:.3021};
const result={model:"CLIP",parts:125,frames:8,results:[hit]};
const response=(data,ok=true)=>({ok,json:async()=>data});
const element=tag=>({
  tag,value:"",children:[],append(...els){this.children.push(...els);},replaceChildren(...els){this.children=els;},
  classList:{toggle(k,v){this[k]=v;}},style:{setProperty(k,v){this[k]=v;}},setAttribute(k,v){this[k]=v;},focus(){}
});
function ui(t,reply=()=>response(result)){
  const savedFetch=global.fetch, nodes={}, calls=[], opened=[], cleared=[], events=[];
  const $=id=>nodes[id]??=element();
  global.document={createElement:element};
  global.fetch=async (url,options)=>{
    calls.push({url,options});
    return url==="/api/inspect/session"?response(state):reply();
  };
  t.after(()=>{global.fetch=savedFetch;delete global.document;});
  const search=install($,frame=>"B · "+frame+".00 s",()=>events,
    (item,check,term)=>opened.push({item,check,term}),()=>cleared.push(search.selected()));
  search.recording("room0");
  t.after(()=>search.recording(null));
  const enter=value=>{$("search-text").value=value;$("search-text").oninput();};
  const submit=()=>$("search-form").onsubmit({preventDefault(){}});
  return {search,$,calls,opened,cleared,events,enter,submit};
}

test("explicit local POST only; method change reuses recording results but resolves the check anew",async t=>{
  const {search,$,calls,opened,cleared,events,enter,submit}=ui(t);
  enter("  bed  ");
  assert.equal(calls.length,0);
  await submit();
  assert.deepEqual(calls.map(c=>c.url),["/api/inspect/session","/api/inspect/query"]);
  assert.match($("search-status").textContent,/125 part observations in 8 frames/);
  const {options}=calls[1];
  assert.equal(options.method,"POST");
  assert.equal(options.headers["X-CrossMaps-Token"],"local-auth");
  assert.deepEqual(JSON.parse(options.body),{scene:"room0",text:"bed"});
  const button=$("search-results").children[0];
  assert.ok(button.children.every(el=>el.tag==="span"));
  assert.deepEqual(button.children.map(s=>s.textContent),["P11","B · 4.00 s","Cosine 0.302"]);
  assert.deepEqual(opened,[{item:hit,check:null,term:"bed"}]);
  assert.equal(search.active(hit),true);
  assert.equal(search.selected(),hit);
  assert.equal($("search-recenter").hidden,false);
  assert.equal($("work").classList["search-active"],true);
  search.deselect();
  assert.equal($("search-recenter").hidden,true);
  assert.equal($("work").classList["search-active"],false);
  assert.deepEqual(cleared,[null]);
  events.push({q:2,t:4,state:"later"});
  button.onclick();
  assert.deepEqual(opened[1],{item:hit,check:{index:0,side:1},term:"bed"});
  assert.equal(calls.length,2);
  $("search-clear").onclick();
  assert.equal(search.active(hit),false);
  assert.equal($("search-results").children.length,0);
  assert.deepEqual(cleared,[null,null]);
});

test("open the top part automatically, switch 3D focus without a clear, and clear once on reset",async t=>{
  const other={frame:6,part:"local:20",owner:"entity:8",score:.28};
  const {search,$,opened,cleared,events,enter,submit}=ui(t,()=>response({...result,results:[hit,other]}));
  events.push({q:4,t:5,state:"confirmed"});
  enter("blue bed");
  await submit();
  const buttons=$("search-results").children;
  assert.deepEqual(buttons.map(b=>b["aria-pressed"]),["true","false"]);
  assert.deepEqual(opened,[{item:hit,check:{index:0,side:0},term:"blue bed"}]);
  buttons[1].onclick();
  assert.deepEqual(opened[1],{item:other,check:null,term:"blue bed"});
  assert.equal(search.selected(),other);
  assert.equal(search.active(hit),false);
  assert.deepEqual(buttons.map(b=>b["aria-pressed"]),["false","true"]);
  assert.deepEqual(cleared,[]);
  assert.equal($("search-recenter").hidden,false);
  search.recording("room1");
  search.deselect();
  assert.deepEqual(cleared,[null]);
  assert.equal(search.selected(),null);
  assert.equal($("search-recenter").hidden,true);
});

test("a late response cannot repopulate another recording",async t=>{
  let release;
  const {search,$,calls,opened,enter,submit}=ui(t,()=>new Promise(resolve=>{release=resolve;}));
  enter("bed");
  const pending=submit();
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal($("search-go").disabled,true);
  search.recording("room1");
  assert.equal(calls[1].options.signal.aborted,true);
  release(response(result));
  await pending;
  assert.equal($("search-text").value,"");
  assert.equal($("search-results").hidden,true);
  assert.equal($("search-results").children.length,0);
  assert.deepEqual(opened,[]);
});

test("show server errors and allow retries without opening a stale part",async t=>{
  const responses=[response({error:"No recorded features."},false),
    response({...result,results:[]})];
  const {$,opened,cleared,enter,submit}=ui(t,()=>responses.shift());
  enter("bed");
  await submit();
  assert.equal($("search-status").textContent,"No recorded features.");
  assert.equal($("search-go").disabled,false);
  await submit();
  assert.match($("search-status").textContent,/No matching parts/);
  assert.equal($("search-results").hidden,true);
  assert.deepEqual(opened,[]);
  assert.deepEqual(cleared,[]);
});

function entityUI(t){
  const nodes={}, $=id=>nodes[id]??=element();
  global.document={createElement:element};
  t.after(()=>delete global.document);
  const scopes=[],agents=[],ids=[];
  return {$,scopes,agents,ids,controls:entityControls($,v=>scopes.push(v),v=>agents.push(v),v=>ids.push(v))};
}

const groups=["A","B","C","D"].map((label,robot)=>({
  robot,label,parts:robot===0?["P22","P55","M65"]:["P18"],frames:8,color:"#abcdef"
}));
const entity={groups,method:"Graph-consistent",connected:true,links:[
  {checks:[103,314],a:"A · P22",b:"B · P18"},
  {checks:[103],a:"A · P55",b:"B · P18"},
  {checks:[201],a:"A · P22",b:"C · P18"},
  {checks:[314],a:"A · P55",b:"D · P18"}
]};
test("entity controls expose local members, specific checks and reversible four-agent isolation",t=>{
  const {$,controls,agents,scopes}=entityUI(t);
  controls.segment();
  assert.equal($("entity-segment")["aria-pressed"],"true");
  $("entity-whole").onclick();
  controls.loading();
  assert.equal($("entity-whole")["aria-pressed"],"true");
  assert.equal($("entity-details").hidden,true);
  controls.show(entity,null);
  assert.match($("entity-status").textContent,/Whole recording · Graph-consistent.*5 matches across 4 distinct part pairs, not a confirmed shared ID/);
  assert.match($("entity-summary").textContent,/3 supporting checks/);
  assert.equal($("entity-key").hidden,false);
  assert.equal($("entity-evidence").children.length,8);
  assert.equal($("entity-evidence").children[4].children[0].textContent,"2 matches");
  assert.equal($("entity-evidence").children[4].children[1],"A · P22 ↔ B · P18 · #103, #314");
  const buttons=$("entity-agents").children;
  assert.equal(buttons.length,4);
  assert.equal(buttons[0].textContent,"A · 3 parts");
  assert.equal(buttons[0].style["--agent"],groups[0].color);
  assert.match(buttons[0].title,/P22, P55, M65\nChecks: #103, #201, #314/);
  assert.match(buttons[3].title,/Checks: #314$/);
  buttons[0].onclick();
  controls.show(entity,0);
  assert.equal($("entity-agents").children[0],buttons[0]);
  assert.deepEqual(buttons.map(b=>b["aria-pressed"]),["true","false","false","false"]);
  buttons[0].onclick();
  buttons[3].onclick();
  assert.deepEqual(agents,[0,null,3]);
  $("entity-segment").onclick();
  assert.deepEqual(scopes,[true,false]);
  controls.segment();
  assert.equal($("entity-agents").hidden,true);
  assert.equal($("entity-evidence").children.length,0);
});

test("a local entity never implies a shared ID, and errors or deselection remove stale controls",t=>{
  const {$,controls}=entityUI(t);
  controls.show({...entity,groups:[groups[0]],connected:false,links:[]},null);
  assert.match($("entity-status").textContent,/Local only.*No direct matches.*No shared map/);
  assert.equal($("entity-summary").textContent,"Local part IDs");
  assert.doesNotMatch($("entity-agents").children[0].title,/Checks/);
  $("entity-details").open=true;
  controls.error();
  assert.equal($("entity-details").open,false);
  assert.equal($("entity-agents").children.length,0);
  assert.match($("entity-status").textContent,/Could not load/);
  controls.hide();
  assert.equal($("entity-panel").hidden,true);
});

test("confirmed controls separate member evidence from trace checks and keep IDs independently selectable",t=>{
  const {$,controls,ids,scopes}=entityUI(t);
  const first={...entity,id:"S3",seed:true,checks:[7,24,85],since:24,groups:groups.slice(1,3),links:[]};
  const second={...first,id:"S5",seed:false,checks:[9,17],since:17,groups:groups.slice(2)};
  const shared={count:7,entities:[first,second]};
  controls.show(first,null,shared);
  const buttons=$("entity-id-options").children;
  assert.deepEqual(buttons.map(b=>b.textContent),["S3 · selected track","S5 · other parts"]);
  assert.deepEqual(buttons.map(b=>b["aria-pressed"]),["true","false"]);
  assert.equal($("entity-whole")["aria-pressed"],"false");
  assert.match($("entity-status").textContent,/Independent support by #24.*final map/);
  assert.equal($("entity-id-explainer").hidden,false);
  assert.equal($("entity-explainer").hidden,true);
  assert.equal($("entity-evidence").children.at(-1).children[1],"#7, #24, #85");
  buttons[1].onclick();
  assert.deepEqual(ids,["S5"]);
  controls.show(second,null,shared);
  assert.deepEqual(buttons.map(b=>b["aria-pressed"]),["false","true"]);
  assert.equal($("entity-evidence").children.at(-1).children[1],"#9, #17");
  $("entity-whole").onclick();
  assert.deepEqual(scopes,[true]);
  controls.show(entity,null,shared);
  assert.equal($("entity-whole")["aria-pressed"],"true");
  assert.deepEqual(buttons.map(b=>b["aria-pressed"]),["false","false"]);
  assert.equal($("entity-id-explainer").hidden,true);
  assert.equal($("entity-explainer").hidden,false);
});

test("no seed, zero IDs and a replay without E36 have distinct displays",t=>{
  const {$,controls}=entityUI(t);
  controls.show(entity,null,{count:3,entities:[{id:"S5",seed:false}]});
  assert.match($("entity-id-note").textContent,/No confirmed ID for the selected part/);
  assert.equal($("entity-id-options").children[0]["aria-pressed"],"false");
  controls.show(entity,null,{count:0,entities:[]});
  assert.equal($("entity-ids").hidden,false);
  assert.match($("entity-id-note").textContent,/No confirmed shared ID in this trace/);
  assert.equal($("entity-id-options").children.length,0);
  controls.show(entity,null);
  assert.equal($("entity-ids").hidden,true);
});
