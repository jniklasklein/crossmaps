const test = require("node:test");
const assert = require("node:assert/strict");
const {slots,entries,example,available,capped,control,chosenArm,showFunnel,searchHighlight} = require("../collab_dashboard/inspect.js");
const {graphHit,entityView,entityHighlight,seedIdentity}=require("../collab_dashboard/inspect.js");

test("a pin resolves the exact source capture even for equal numeric suffixes",()=>{
  const graph={pairs:[{sides:[{part:"a:55"},{part:"b:55"}]}],
    locals:[{key:"local:1:0",side:1,id:"b:maskseg:55"}]};
  const e={q:7,t:15};
  assert.equal(graphHit(graph,"0:1",e).hit.frame,15);
  assert.equal(graphHit(graph,"0:0",e).hit.part,"a:55");
  assert.equal(graphHit(graph,"local:1:0",e).hit.part,"b:maskseg:55");
  assert.equal(graphHit(graph,null,e),null);
});

test("isolate exactly one agent without mutating combined entity or part labels",()=>{
  const entity=entityView({connected:true,groups:[
    {robot:0,parts:[{id:"a:1"},{id:"a:maskseg:1",aux:true}],points:[[0,1,1]]},
    {robot:1,parts:[{id:"b:5"}],points:[[1,2,3]]}],
    links:[{check:12,query:{robot:1,part:"b:5"},peer:{robot:0,part:"a:1"}},
           {check:17,query:{robot:0,part:"a:1"},peer:{robot:1,part:"b:5"}}]},
    ["rover_a","rover_b"],"Graph-consistent");
  assert.deepEqual(entity.groups[0].parts,["P1","M1"]);
  assert.deepEqual(entity.links,[{checks:[12,17],a:"B · P5",b:"A · P1"}]);
  const pin={entity,term:"red chair"};
  assert.deepEqual(entityHighlight(pin,0).points,[[0,1,1]]);
  assert.equal(entityHighlight(pin,2),null);
  assert.equal(entityHighlight(pin,null).points.length,2);
  assert.equal(seedIdentity(entity),null);
  assert.equal(entity.shared,undefined);
});

test("one confirmed ID uses only its measured members, never trace co-masks or other IDs",()=>{
  const member=(robot,id,x)=>({robot,parts:[{id}],points:[[x,0,1]]});
  const chair=[member(0,"local:22",1),member(1,"peer:18",2)];
  const other=[member(0,"other:22",3),member(2,"other:18",4)];
  const shared={count:12,entities:[
    {id:"S01",seed:false,groups:other,checks:[22,41],since:41},
    {id:"S09",seed:true,groups:chair,checks:[12,103,112],since:103}
  ]};
  const trace={connected:true,links:[],shared,groups:[
    {robot:0,parts:[{id:"mask:22",aux:true},{id:"local:22"},{id:"other:22"}],points:[[5,0,1],[1,0,1],[3,0,1]]},
    chair[1],other[1]
  ]};
  const entity=entityView(trace,["rover_a","rover_b","rover_c"],"Graph-consistent");
  assert.equal(seedIdentity(entity),"S09");
  const pin={term:"red chair",entity,sharedId:seedIdentity(entity)};
  const cloud=entityHighlight(pin,null);
  assert.equal(cloud.label,"S09 · A + B");
  assert.deepEqual(cloud.points,[[1,0,1],[2,0,1]]);
  assert.deepEqual(cloud.groups[0].parts,["P22"]);
  assert.equal(entityHighlight(pin,2),null);
  assert.deepEqual(entityHighlight({...pin,sharedId:"S01"},0).points,[[3,0,1]]);
  assert.equal(entityHighlight({...pin,sharedId:"missing"},null),null);
  assert.equal(entityHighlight({...pin,sharedId:null},null).points.length,5);
  assert.deepEqual(entity.shared.entities[1].checks,[12,103,112]);
  assert.equal(entity.shared.entities[1].since,103);
  assert.equal(entity.shared.count,12);
});

test("a related, missing or ambiguous identity cannot claim the selected part",()=>{
  for(const rows of [[],[{id:"S2",seed:false}],[{id:"S1",seed:true},{id:"S2",seed:true}]]){
    assert.equal(seedIdentity({shared:{entities:rows}}),null);
  }
});

test("3D search uses the displayed camera's full pose and never guesses a missing transform",()=>{
  const pin={term:"bed",hit:{part:"A:107",points:[[1,2,3],[-1,0,2]]}};
  const camera={transform:[[0,0,1,7],[0,1,0,3],[-1,0,0,1],[0,0,0,1]]};
  assert.deepEqual(searchHighlight(pin,camera),{
    label:"bed · P107",points:[[10,5,0],[9,3,2]],forward:[1,0,0]
  });
  assert.equal(searchHighlight(pin,null),null);
  assert.equal(searchHighlight(null,camera),null);
});

test("alternative lookup keeps the same query, peer and slot instead of matching on index",()=>{
  const candidate={q:1,t:2,peer:"C",order:1,state:"later"};
  const events={CL:[{...candidate,peer:"D"},{...candidate,order:0},{...candidate,t:4}],
                G:[candidate]};
  const ids=slots({events});
  assert.deepEqual(entries(events.G,"changed",events.CL,ids.CL),[0]);
  assert.deepEqual(entries(events.G,"used",events.CL,ids.CL),[0]);
  assert.deepEqual(entries(events.G,"blocked",events.CL,ids.CL),[]);
  assert.deepEqual(entries(events.CL,"changed",events.CL,ids.CL),[]);
});
test("find the recorded Aria example by capture identity, not a row number",()=>{
  const frames=[{id:"rover_b_00320"},{id:"rover_c_00020"},{id:"rover_c_00200"}];
  assert.equal(example("room0",[{q:0,t:1,state:"confirmed"},{q:0,t:2}],frames),1);
});
test("only list arms with recorded events and scores; compare like deferral policies",()=>{
  const data={events:{G:[],S:[],J:[]},arms:{G:{},S:{},J:{},K:{}}};
  assert.deepEqual(available(data,capped),["G","S","J"]);
  assert.equal(chosenArm(data,null,"room0"),"J");
  assert.equal(chosenArm(data,"G","room0"),"G");
  assert.equal(chosenArm(data,null,"20261217"),"S");
  data.events.K=[];
  assert.equal(chosenArm(data,null,"20261217"),"K");
  delete data.events.K;
  delete data.arms.J;
  assert.deepEqual(available(data,capped),["G","S"]);
  assert.equal(chosenArm(data,"J","room0"),"G");
  assert.deepEqual(control,{J:"G",K:"S",D:"J",F:"J",O:"J",T:"K",L:"K",H:"K",I:"J",Y:"K",N:"O",B:"H",
                            HG:"N",HD:"B",GC:"N",GD:"B"});
});
test("local grouping replays prefer the composed stage but honour deep links to the original",()=>{
  const rows=["G","J","K","D","F","O","T","L","H"];
  const data={events:Object.fromEntries(rows.map(k=>[k,[]])),arms:Object.fromEntries(rows.map(k=>[k,{}]))};
  assert.deepEqual(available(data,capped),rows);
  assert.equal(chosenArm(data,null,"room0"),"O");
  assert.equal(chosenArm(data,null,"20261217"),"H");
  assert.equal(chosenArm(data,"F","room0"),"F");
  assert.equal(chosenArm(data,"J","room0"),"J");
  assert.equal(chosenArm(data,"K","room0"),"K");
});
test("parts-first replays preserve original-group links and prefer matching deferral settings",()=>{
  const rows=["G","J","K","O","H","I","Y","N","B"];
  const data={events:Object.fromEntries(rows.map(k=>[k,[]])),arms:Object.fromEntries(rows.map(k=>[k,{}]))};
  assert.deepEqual(available(data,capped),rows);
  assert.equal(chosenArm(data,null,"room0"),"N");
  assert.equal(chosenArm(data,null,"20261217"),"B");
  for(const k of rows)assert.equal(chosenArm(data,k,"room0"),k);
  delete data.arms.N;
  delete data.events.B;
  assert.equal(chosenArm(data,null,"room0"),"I");
  assert.equal(chosenArm(data,null,"20261217"),"Y");
});
test("assignment comparisons use the same budget and like-for-like deferral settings",()=>{
  const rows=["N","B","HG","HD","GC","GD"];
  const data={events:Object.fromEntries(rows.map(k=>[k,[]])),arms:Object.fromEntries(rows.map(k=>[k,{}]))};
  assert.deepEqual(available(data,capped),rows);
  for(const arm of rows)assert.equal(chosenArm(data,arm,"room0"),arm);
  assert.equal(chosenArm(data,null,"room0"),"GC");
  assert.equal(chosenArm(data,null,"20261217"),"GD");
  for(const [a,b] of [["GC","GD"],["HG","HD"]]){
    assert.equal(control[a],"N");
    assert.equal(control[b],"B");
  }
});

test("Greedy diagnostic separates known query fits from repeated category or object observations",t=>{
  const nodes={}, element=()=>({replaceChildren(...items){this.items=items;},append(item){this.count=item.textContent;}});
  const $=id=>nodes[id]??=element();
  global.document={createElement:element};
  t.after(()=>delete global.document);
  const observations={kind:"category",checks:7,stages:[38,29,25,19,12,10]};
  const funnel={total:81,queries:[22,19,17,14,13,9],measured:87,possible:321,exact:false,observations};
  showFunnel($,funnel);
  assert.equal($("funnel").hidden,false);
  assert.equal($("funnel").open,false);
  assert.deepEqual($("query-stages").items.map(i=>+i.count),funnel.queries);
  assert.match($("query-coverage").textContent,/87 \/ 321 directed pairs measured.*only known fits.*unknown.*later proofs/);
  assert.deepEqual($("observation-stages").items.map(i=>+i.count),observations.stages);
  assert.match($("observation-scope").textContent,/categories only, not physical identity/);
  showFunnel($,{...funnel,exact:true,measured:321,observations:{...observations,kind:"object"}});
  assert.doesNotMatch($("query-coverage").textContent,/unknown/);
  assert.match($("observation-scope").textContent,/physical objects, excluding architecture/);
  showFunnel($,{...funnel,observations:null});
  assert.equal($("observation-audit").hidden,true);
  showFunnel($,null);
  assert.equal($("funnel").hidden,true);
});
