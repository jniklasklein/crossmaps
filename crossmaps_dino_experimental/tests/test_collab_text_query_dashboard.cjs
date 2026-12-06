"use strict";
const { test } = require("node:test");
const assert = require("node:assert/strict");
const { clipCloud, queryScope, installClipSearch } = require("../collab_dashboard/text-query.js");

class Element {
  value=""; textContent=""; hidden=true; children=[]; handlers={};
  addEventListener(name,fn){this.handlers[name]=fn;}
  fire(name){return this.handlers[name]({preventDefault(){}});}
  removeAttribute(k){delete this[k];}
  replaceChildren(...children){this.children=children;}
  append(child){this.children.push(child);}
  child(){const n=new Element();this.append(n);return n;}
  createTHead(){return this.child();} createTBody(){return this.child();}
  insertRow(){return this.child();} insertCell(){return this.child();}
  allText(){return String(this.textContent)+" "+this.children.map(c=>c.allText?.()??"").join(" ");}
}
function setup(t){
  for(const [k,value] of Object.entries({document:{createElement:()=>new Element()},Option:class {constructor(text,value){Object.assign(this,{text,value});}}})){
    const was=Object.getOwnPropertyDescriptor(globalThis,k);
    Object.defineProperty(globalThis,k,{value,configurable:true});
    t.after(()=>{if(was)Object.defineProperty(globalThis,k,was);else delete globalThis[k];});
  }
  const nodes=new Map(), $=id=>{if(!nodes.has(id))nodes.set(id,new Element());return nodes.get(id);};
  const state={map_generation:"gen",mode:"live",revision:4,_dashboard:{command_token:"nonce"},
    robots:[{robot_id:"rover_a",session_id:"a1",shared_entity_revision:"aa"},{robot_id:"rover_b",session_id:"b1",shared_entity_revision:"bb"}]};
  let online=true;const queue=[],clouds=[];
  t.mock.method(globalThis,"fetch",(path,opts)=>new Promise(resolve=>{
    const payload=JSON.parse(opts.body);
    queue.push({path,opts,payload,finish(extra={}){
      const robot=state.robots.find(r=>r.robot_id===payload.robot);
      resolve({ok:true,json:async()=>({...payload,ok:true,generation:"gen",revision:4,recorded:false,model:"clip",
        session_id:robot?.session_id,stamp_ns:"100",age_s:2,capture_id:"f1",jpeg_base64:"AQI=",
        points:[[0,0,1,.2]],capture_count:1,ownership_basis:"capture_owners_v1",entities:[],
        ...extra})});}});
  }));
  const ui=installClipSearch($,()=>state,()=>online,()=>({gl:true,update(c){clouds.push(c);},draw(){}}));
  $("query-mode").value="heatmap";$("query-text").value=" watering can ";ui.refresh();
  t.after(()=>ui.clear());
  return {ui,$,state,queue,clouds,submit:()=>$("query-form").fire("submit"),
    disconnect(){online=false;ui.refresh();}};
}

test("bounded map cloud skips malformed or nonfinite observations and saturates the fixed scale",()=>{
  const points=[[-1,0,1,-.4],[1,2,3,.2],[4,5,6,2],null,[],[0,0,NaN,.4],[0,0,0,".3"]];
  const c=clipCloud({points});
  assert.deepEqual(c.positions,[-1,0,1,1,2,3,4,5,6]);
  assert.deepEqual(c.colors,[51,71,123,68,169,165,255,214,84]);
  assert.equal(clipCloud({points:Array(12003).fill(points[0])}).positions.length,3*12000);
  assert.deepEqual(clipCloud({}).positions,[]);
});
test("scope keys identify source sessions, not their display order",()=>{
  const s={map_generation:"g",mode:"recorded_replay",robots:[{id:"B",session_id:"s2"},{robot_id:"A",session_id:"s1"}]};
  assert.equal(queryScope(s),queryScope({...s,robots:[...s.robots].reverse()}));
  assert.notEqual(queryScope(s),queryScope({...s,mode:"live"}));
  assert.notEqual(queryScope(s),queryScope({...s,map_generation:"other"}));
  assert.notEqual(queryScope(s),queryScope({...s,robots:[s.robots[0],{id:"A",session_id:"new"}]}));
});
test("source/mode switch aborts old request and even an out-of-order reply cannot replace the new result",async t=>{
  const x=setup(t),{$,queue}=x;
  const old=x.submit(), first=queue[0];
  assert.equal(first.path,"/api/query");assert.equal(first.opts.headers["X-CrossMaps-Token"],"nonce");
  assert.deepEqual(first.payload,{text:"watering can",robot:"map",mode:"heatmap"});
  $("query-source").value="rover_b";$("query-source").fire("change");
  $("query-mode").value="entities";$("query-mode").fire("change");
  assert.equal(first.opts.signal.aborted,true);
  const next=x.submit();
  queue[1].finish({entities:[{rank:1,local_id:"4",score:.32,pixels:38}]});await next;
  assert.equal($("query-image").hidden,false);assert.equal($("query-world").hidden,true);
  assert.match($("query-ranking").allText(),/Local rover_b · 4/);
  assert.match($("query-caption").textContent,/Unassigned pixels are not ranked/);
  first.finish();await old;
  assert.equal($("query-world").hidden,true);assert.equal($("query-image").hidden,false);
  assert.match($("query-status").textContent,/rover_b/);
});
test("changed map generation rejects in-flight result; disconnect drops displayed snapshots",async t=>{
  const x=setup(t),{$,queue}=x;const first=x.submit();
  x.state.map_generation="new";x.ui.refresh();assert.equal(queue[0].opts.signal.aborted,true);
  queue[0].finish();await first;assert.equal($("query-result").hidden,true);
  const next=x.submit();queue[1].finish({generation:"new"});await next;
  assert.equal($("query-world").hidden,false);assert.equal($("query-image").hidden,true);
  assert.equal(x.clouds.at(-1).positions.length,3);assert.match($("query-caption").textContent,/Includes measured segments/);
  x.disconnect();assert.equal($("query-result").hidden,true);assert.equal($("query-go").disabled,true);
  assert.deepEqual(x.clouds.at(-1).positions,[]);
});
test("wrong camera session, source, or mode in a valid HTTP response cannot display pixels",async t=>{
  const x=setup(t),{$,queue}=x;$("query-source").value="rover_a";
  for(const extra of [{session_id:"stale"},{mode:"entities"},{robot:"rover_b"},{generation:"previous"}]){
    const job=x.submit();queue.at(-1).finish(extra);await job;
    assert.equal($("query-result").hidden,true);assert.equal($("query-image").src,undefined);
  }
});
test("explicit clear invalidates pending request even when fetch ignores abort",async t=>{
  const x=setup(t),{$,queue}=x,job=x.submit();
  $("query-clear").fire("click");queue[0].finish();await job;
  assert.equal(queue[0].opts.signal.aborted,true);assert.equal($("query-result").hidden,true);
  assert.equal($("query-go").disabled,false);
});
test("a peer unlink removes both pending and displayed entity results, not a geometric heatmap",async t=>{
  const x=setup(t),{$,queue}=x;$("query-source").value="rover_a";
  let job=x.submit();queue.at(-1).finish();await job;
  const heat=$("query-image").src;
  x.state.robots[1].shared_entity_revision="b-new";x.ui.refresh();
  assert.equal($("query-image").src,heat);assert.equal($("query-result").hidden,false);
  $("query-mode").value="entities";$("query-mode").fire("change");job=x.submit();
  const stale=queue.at(-1);x.state.robots[1].shared_entity_revision="unlink";x.ui.refresh();
  assert.equal(stale.opts.signal.aborted,true);stale.finish();await job;
  assert.equal($("query-result").hidden,true);assert.match($("query-status").textContent,/Entity links changed/);
  job=x.submit();queue.at(-1).finish({entities:[{rank:1,local_id:"3",shared_id:"known",score:.22,pixels:100}]});await job;
  assert.match($("query-ranking").allText(),/Shared known/);
  x.state.robots[0].shared_entity_revision="withdrawn";x.ui.refresh();
  assert.equal($("query-result").hidden,true);assert.doesNotMatch($("query-ranking").allText(),/known/);
});
