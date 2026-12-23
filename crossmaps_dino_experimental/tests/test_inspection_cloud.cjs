"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const InspectionCloud = require("../collab_dashboard/inspection-cloud.js");

function fixture(t) {
  const callbacks = new Map(), events = new Map(), labels = [], strokes = [], dashes = [], arcs = [];
  const fills = [];
  let path;
  let resize, detached, id = 0, image;
  global.window = {
    devicePixelRatio:2,
    addEventListener:(type,fn) => events.set(type,fn),
    removeEventListener:type => events.delete(type),
    requestAnimationFrame:fn => { callbacks.set(++id,fn); return id; },
    cancelAnimationFrame:key => callbacks.delete(key)
  };
  global.ResizeObserver = class {
    constructor(cb) { resize = cb; }
    observe() {}
    disconnect() { detached = true; }
  };
  t.after(() => { delete global.window; delete global.ResizeObserver; });
  const ctx = {
    createImageData:(width,height) => ({width,height,data:new Uint8ClampedArray(width*height*4)}),
    putImageData:im => { image = im; },
    fillText:(str,x,y) => labels.push([str,x,y]),
    measureText:s => ({width:s.length*7}),
    stroke() { strokes.push(this.strokeStyle); },
    beginPath() { path = []; }, closePath() {}, moveTo() {}, lineTo() {},
    arc(x,y,r,start,end) { arcs.push([x,y,r]); path.push([x,y,r,start,end]); },
    fill() { fills.push({color:this.fillStyle,path}); },
    fillRect() {}, setTransform() {}, setLineDash(pattern) { dashes.push(pattern); }
  };
  const box = {width:400,height:240,left:0,top:0};
  const canvas = {
    style:{cursor:"default"}, getContext:()=>ctx, getBoundingClientRect:()=>box,
    setPointerCapture() {}, hasPointerCapture() { return false; },
    addEventListener:window.addEventListener, removeEventListener:window.removeEventListener,
  };
  const viewer = new InspectionCloud(canvas);
  const draw = () => {
    assert.equal(callbacks.size,1);
    labels.length = strokes.length = dashes.length = arcs.length = fills.length = 0;
    const fn = callbacks.values().next().value;
    callbacks.clear();
    fn();
  };
  const pixel = (x,y) => {
    const index = 4*(image.width*y+x);
    return Array.from(image.data.slice(index,index+4));
  };
  return {viewer,canvas,box,draw,labels,strokes,dashes,arcs,fills,events,callbacks,pixel,resize,detached:()=>detached};
}

test("top-down depth buffer respects z, point colour, rover palette and pixel ratio", t => {
  const {viewer,canvas,box,draw,pixel,resize} = fixture(t);
  const points = [[0,0,2,1,1,2,3],[0,0,0,0,50,60,70],[NaN,0,0,1,1,1,1]];
  viewer.setData({points});
  viewer.top();
  draw();
  assert.equal(canvas.width,800);
  assert.deepEqual(pixel(400,240),[1,2,3,255]);
  viewer.color("rover");
  viewer.setData({points:[...points].reverse()});
  draw();
  assert.deepEqual(pixel(400,240),[0xb5,0x9a,0xfe,255]);
  box.width = 500;
  window.devicePixelRatio = 1;
  resize();
  draw();
  assert.deepEqual(pixel(250,120),[0xb5,0x9a,0xfe,255]);
  viewer.setData({points:[]});
  draw();
  assert.equal(pixel(250,120)[3],0);
  viewer.destroy();
});

test("coincident cameras keep separate labels; trajectories, selected edges and metric scale draw", t => {
  const {viewer,labels,draw,strokes,events,callbacks,detached,canvas} = fixture(t);
  const data = {
    paths:[{index:2,points:[[-1,0,0], [1,0,0]]}],
    edges:[{a:[0,0,0],b:[0,1,0],selected:true}],
    cameras:[0,1].map(index=>({index,position:[0,0,0],forward:[1,0,0],label:"View "+index}))
  };
  viewer.setData(data);
  draw();
  assert.deepEqual(labels.slice(0,2).map(l=>l[0]),["View 0","View 1"]);
  assert.ok(Math.abs(labels[0][2]-labels[1][2])>=22);
  assert.ok(strokes.includes("#ffbc69") && strokes.includes("#ffda84"));
  const scale = labels[2][0];
  assert.match(scale,/ (cm|m)$/);
  events.get("wheel")({deltaY:-1000,clientX:200,clientY:120,preventDefault() {}});
  viewer.setData(data);
  draw();
  assert.notEqual(labels.at(-1)[0],scale);
  viewer.fit();
  draw();
  assert.equal(labels[2][0],scale);
  const start = labels[0][2];
  events.get("pointerdown")({button:0,pointerId:1,clientX:40,clientY:40});
  events.get("pointermove")({pointerId:1,clientX:40,clientY:100});
  events.get("pointerup")({pointerId:1});
  draw();
  assert.notEqual(labels[0][2],start);
  viewer.top();
  viewer.destroy();
  assert.equal(canvas.style.cursor,"default");
  assert.equal(events.size,0);
  assert.equal(callbacks.size,0);
  assert.equal(detached(),true);
});

test("overlapping evidence pins have distinct badges, matching focus, no selection on orbit", t => {
  const {viewer,labels,draw,strokes,dashes,events,box} = fixture(t);
  const selected = [];
  const graph = {
    nodes:[
      {key:"a:123",side:0,label:"A1",position:[0,0,0],color:"#ffaa00"},
      {key:"b:547",side:1,label:"B1",position:[0,0,0],color:"#ffaa00"},
      {key:"a:456",side:0,label:"A2",position:[.5,0,0],color:"#aaff00"},
      {key:"missing",side:1,label:"B2",position:[NaN,0,0],color:"#aaff00"}
    ],
    edges:[
      {a:"a:123",b:"b:547",kind:"match",weight:1},
      {a:"a:123",b:"a:456",kind:"spatial",weight:.6},
      {a:"a:456",b:"missing",kind:"match",weight:.7}
    ],
    selected:null,onSelect:key=>selected.push(key)
  };
  box.left = 71; box.top = 158;
  viewer.graph(graph);
  viewer.top();
  draw();
  assert.ok(dashes.some(d=>d.join()==="4,4"));
  assert.ok(strokes.includes("#8df5e9"));
  assert.equal(labels.some(l=>l[0]==="B2"),false);
  const [,x,y] = labels.find(l=>l[0]==="A1");
  const [,u,v] = labels.find(l=>l[0]==="B1");
  assert.ok(Math.hypot(u-x,v-y)>=40);
  const e = {button:0,pointerId:2,pointerType:"touch",clientX:box.left+x,clientY:box.top+y};
  events.get("pointerdown")(e);
  events.get("pointermove")({...e,clientX:e.clientX+2});
  events.get("pointerup")(e);
  assert.deepEqual(selected,["a:123"]);
  assert.equal(viewer.yaw,0);
  viewer.graph({...graph,selected:"a:123"});
  draw();
  assert.equal(strokes.filter(s=>s==="#fff").length,2);
  events.get("pointerdown")(e);
  events.get("pointerup")(e);
  events.get("pointerdown")(e);
  events.get("pointercancel")(e);
  events.get("pointerdown")(e);
  events.get("pointermove")({...e,clientX:e.clientX+50});
  events.get("pointerup")(e);
  assert.notEqual(viewer.yaw,0);
  assert.deepEqual(selected,["a:123",null]);
  assert.equal(graph.nodes[0].x,undefined);
  viewer.graph(null);
  draw();
  assert.equal(labels.length,1);
  events.get("pointerdown")(e);
  events.get("pointerup")(e);
  assert.deepEqual(selected,["a:123",null]);
  viewer.destroy();
});

test("hovering measured surfaces outlines both agents, prioritizes depth and small objects", t => {
  const {viewer,canvas,draw,dashes,events} = fixture(t);
  const hover = [];
  const node = (key,side,size,z) => ({
    key,side,label:key,color:"#ffaa00",position:[0,0,z],
    points:[[-size,-size,z],[size,-size,z],[size,size,z],[-size,size,z],[0,0,z],[NaN,1,1]]
  });
  const graph = {
    nodes:[node("A1",0,1,0),node("B1",1,.8,0),node("A2",0,.9,1)],
    edges:[{a:"A1",b:"B1",kind:"match"}],onHover:key=>hover.push(key)
  };
  viewer.setData({points:[[-1,-1,0,0,0,0,0],[1,1,0,0,0,0,0]]});
  viewer.graph(graph);
  viewer.top();
  draw();
  const move = x=>events.get("pointermove")({pointerId:1,clientX:x,clientY:150});
  move(245);
  assert.equal(canvas.style.cursor,"pointer");
  assert.deepEqual(hover,["A2"]);
  draw();
  assert.equal(dashes.some(d=>d.join()==="9,5"),false);
  viewer.graph({...graph,nodes:graph.nodes.slice(0,2)});
  draw();
  move(245);
  move(246);
  draw();
  assert.deepEqual(hover,["A2","B1"]);
  assert.ok(dashes.some(d=>d.join()==="9,5"));
  events.get("pointerleave")();
  draw();
  assert.equal(hover.at(-1),null);
  assert.equal(canvas.style.cursor,"grab");
  assert.equal(dashes.some(d=>d.join()==="9,5"),false);
  viewer.graph({...graph,hovered:"A1"});
  draw();
  assert.ok(dashes.some(d=>d.join()==="9,5"));
  viewer.destroy();
});

test("shared image picker preserves samples and chooses the nearest visible support", () => {
  const {hull,pickSurface} = InspectionCloud;
  const samples = [[90,10,-3],[50,50,-3],[10,10,-3],[90,90,-3],[10,90,-3]];
  const path = hull(samples);
  assert.equal(path.length,4);
  assert.deepEqual(samples[0],[90,10,-3]);
  const a = {key:"rear",samples,path};
  const b = {key:"front",samples:[[52,53,-2]],path:[[52,53,-2]]};
  assert.equal(pickSurface([a,b],50,50),"front");
  assert.equal(pickSurface([a,b],27,30),"rear");
  assert.equal(pickSurface([a,b],1,1),null);
  assert.equal(pickSurface([],0,0),null);
});

test("hover redraw reuses the point raster but orbit and recolour invalidate it", t => {
  const {viewer,draw,events} = fixture(t);
  let samples = 0;
  const point = [0,0,0,0,0,0,0];
  Object.defineProperty(point,0,{get:()=>{ samples++; return 0; }});
  viewer.setData({points:[point]});
  draw();
  const before = samples;
  viewer.graph({nodes:[{key:"one",side:0,label:"A1",position:[0,0,0],color:"#ffaa00"}],edges:[]});
  draw();
  events.get("pointermove")({clientX:200,clientY:120});
  draw();
  assert.equal(samples,before);
  viewer.color("rover");
  draw();
  assert.ok(samples>before);
  const after = samples;
  events.get("pointerdown")({pointerId:1,button:0,clientX:200,clientY:120});
  events.get("pointermove")({pointerId:1,clientX:225,clientY:120});
  draw();
  assert.ok(samples>after);
  viewer.destroy();
});

test("query callout survives graph changes without inventing pins, edges or raster work", t => {
  const {viewer,draw,labels,strokes,dashes,arcs} = fixture(t);
  let reads = 0;
  const point = [0,0,0,0,60,70,80];
  Object.defineProperty(point,0,{get:()=>{ reads++; return 0; }});
  viewer.setData({points:[point]});
  const graph = {nodes:[{key:"one",side:0,label:"A1",position:[0,0,0],color:"#ffaa00"}],edges:[]};
  viewer.graph(graph);
  draw();
  const before = reads;
  const result = {points:[[0,0,0],[NaN,1,1],null],label:"bed · P123"};
  assert.ok(viewer.highlight(result));
  result.points[0][0] = 100;
  for (const overlay of [graph,{...graph,selected:"one"},{...graph,hovered:"one"},null]) {
    viewer.graph(overlay);
    draw();
    assert.equal(labels.at(-1)[0],"bed · P123");
    assert.deepEqual(arcs.filter(a=>a[2]===9),[[200,120,9]]);
    assert.equal(viewer.graphHits.length,overlay?1:0);
    assert.ok(strokes.includes("#dfff36"));
    assert.equal(dashes.some(d=>d.join()==="4,4"),false);
    assert.equal(reads,before);
  }
  viewer.highlight(null);
  assert.equal(viewer.focusHighlight(),false);
  draw();
  assert.equal(labels.length,1);
  assert.equal(strokes.includes("#dfff36"),false);
  assert.equal(reads,before);
  viewer.destroy();
});

test("focus before first draw orbits a measured 3D result; pin tracks RGB-D after zoom, top and fit", t => {
  const {viewer,draw,events,pixel,arcs,labels,box,resize} = fixture(t);
  const p = [4,2,1];
  const points = [[-3,-3,-1,0,4,4,4],[6,7,3,0,4,4,4],[...p,0,91,92,93]];
  viewer.setData({points});
  viewer.highlight({points:[p,[4.1,2,1],[3.9,2,1]],label:"table",forward:[1,0,0]});
  assert.ok(viewer.focusHighlight());
  assert.equal(viewer.yaw,-Math.PI/2);
  assert.ok(viewer.zoom>1 && viewer.zoom<=32);
  const aligned = () => {
    draw();
    const [x,y] = arcs.find(a=>a[2]===9);
    assert.deepEqual(pixel(Math.round(2*x),Math.round(2*y)),[91,92,93,255]);
    assert.equal(labels.at(-1)[0],"table");
    return [x,y];
  };
  assert.deepEqual(aligned(),[200,120]);
  events.get("pointerdown")({pointerId:1,button:0,clientX:200,clientY:120});
  events.get("pointermove")({pointerId:1,clientX:240,clientY:160});
  events.get("pointerup")({pointerId:1});
  assert.deepEqual(aligned(),[200,120]);
  events.get("wheel")({deltaY:160,clientX:300,clientY:160,preventDefault() {}});
  assert.ok(aligned()[0]>200);
  box.width = 530;
  resize();
  aligned();
  viewer.top();
  assert.equal(viewer.zoom,1);
  assert.ok(aligned()[0]>265);
  viewer.fit();
  aligned();
  viewer.destroy();
});

test("highlight without a cloud uses its own bounds and invalid replacements clear the callout", t => {
  const {viewer,draw,labels,box} = fixture(t);
  box.width=100;
  assert.ok(viewer.highlight({points:[[2,1,0]],forward:[NaN,0,0],label:"  "}));
  assert.ok(viewer.focusHighlight());
  draw();
  assert.equal(labels.at(-1)[0],"Query");
  assert.equal(viewer.highlight({points:[[1,2],[Infinity,0,0]]}),false);
  assert.equal(viewer.highlight({points:"invalid"}),false);
  assert.equal(viewer.focusHighlight(),false);
  draw();
  assert.equal(labels.some(l=>l[0]==="Query"),false);
  viewer.destroy();
});

test("multi-agent highlights split coincident samples, reuse one pin and separate again on orbit", t => {
  const {viewer,draw,labels,arcs,fills,events} = fixture(t);
  const points = [[0,0,-1],[0,0,1],[.25,0,0],[-.25,0,0]];
  const groups = [
    {label:"A",color:"#55F",points:[[.25,0,0],[0,0,-1]]},
    {label:"B",color:"#ff3366",points:[[-.25,0,0],[0,0,1]]}
  ];
  assert.ok(viewer.highlight({points,groups,label:"shared desk"}));
  viewer.top();
  draw();
  assert.equal(labels.at(-1)[0],"shared desk");
  assert.equal(labels.length,2); // a scale and a single callout
  assert.equal(arcs.filter(a=>a[2]===9).length,1);
  assert.deepEqual(fills.map(f=>f.color),["#0b111a","#55F","#ff3366"]);
  const slices = () => fills.slice(1).flatMap(f=>f.path).filter(a=>a[4]-a[3]<2*Math.PI);
  assert.ok(slices().every(([x,y])=>Math.hypot(x-200,y-120)<1e-8));
  assert.deepEqual(slices().map(a=>a.slice(3)),[[0,Math.PI],[Math.PI,2*Math.PI]]);
  assert.ok(fills[1].path.some(([x])=>x>200));
  assert.ok(fills[2].path.some(([x])=>x<200));
  assert.equal(viewer.graphHits.length,0);
  groups[0].color="#000";
  groups[1].points.length=0;
  events.get("pointerdown")({pointerId:1,button:0,clientX:200,clientY:120});
  events.get("pointermove")({pointerId:1,clientX:200,clientY:100});
  events.get("pointerup")({pointerId:1});
  draw();
  assert.deepEqual(slices(),[]);
  assert.deepEqual(fills.slice(1).map(f=>[f.color,f.path.length]),[["#55F",2],["#ff3366",2]]);
  viewer.destroy();
});

test("query group decoration cannot invent geometry and missing colours fall back to lime", t => {
  const {viewer,draw,fills} = fixture(t);
  const points = [[0,0,0],[1,1,1]];
  const invalid = [null,{color:"red",points},{color:"#123",points:[[1,0,0],null,[NaN,0,1]]}];
  viewer.highlight({points,groups:invalid});
  viewer.top();
  draw();
  assert.deepEqual(fills.map(f=>f.color),["#0b111a","#dfff36","#fbffc7"]);
  viewer.highlight({points,groups:[...invalid,{color:"#00ffee",points:[[0,0,0]]}]});
  draw();
  assert.deepEqual(fills.map(f=>[f.color,f.path.length]),[["#0b111a",2],["#00ffee",1],["#dfff36",1]]);
  viewer.highlight({points});
  draw();
  assert.deepEqual(fills.map(f=>f.color),["#0b111a","#dfff36","#fbffc7"]);
  viewer.destroy();
});

test("dense multi-agent surfaces batch by colour and keep individual samples legible", t => {
  const {viewer,draw,fills,arcs} = fixture(t);
  const colors = ["#55ddff","#f58aff","#ff7755","#aaef51"];
  const groups = colors.map((color,i)=>({color,points:Array.from({length:2500},(_,k)=>
    [k%50/50,Math.floor(k/50)/50,i*.01])}));
  viewer.highlight({points:groups.flatMap(g=>g.points),groups});
  viewer.top();
  draw();
  assert.equal(arcs.filter(a=>a[2]===9).length,1);
  assert.deepEqual(fills.map(f=>f.color),["#0b111a",...colors]);
  for (const {path} of fills.slice(1)) {
    assert.equal(path.length,2500);
    assert.ok(path.every(([,,r,start,end])=>r<3.5 && end-start===Math.PI/2));
  }
  viewer.destroy();
});

test("hidden graph cancels hover and pending clicks, then restores the newest model", t => {
  const {viewer,canvas,events,labels,strokes,draw} = fixture(t);
  const hovers = [], clicks = [];
  const node = {key:"a",label:"A",side:0,position:[0,0,0],points:[[0,0,0]],color:"#ff00cc"};
  const graph = {nodes:[node],edges:[],selected:"a",onSelect:k=>clicks.push(k),
    onHover:k=>{ hovers.push(k); graph.hovered=k; viewer.graph(graph); }};
  viewer.graph(graph);
  draw();
  const e = {button:0,pointerId:1,clientX:200,clientY:120};
  events.get("pointermove")(e);
  assert.equal(viewer.hit(e),"a");
  assert.equal(canvas.style.cursor,"pointer");
  events.get("pointerdown")(e);
  viewer.graphVisible(false);
  assert.deepEqual(hovers,["a",null]);
  assert.equal(viewer.hit(e),null);
  assert.equal(viewer.hoverKey,null);
  draw();
  assert.equal(labels.some(l=>l[0]==="A"),false);
  assert.equal(strokes.includes(node.color),false);
  assert.equal(graph.selected,"a");
  viewer.graphVisible(true);
  draw();
  events.get("pointerup")(e);
  assert.deepEqual(clicks,[]);
  assert.equal(canvas.style.cursor,"grab");

  viewer.graphVisible(false);
  viewer.graph({...graph,nodes:[{...node,key:"b",label:"B"}],selected:"b"});
  draw();
  assert.equal(viewer.graphHits.length,0);
  events.get("pointermove")(e);
  events.get("pointerdown")(e);
  events.get("pointerup")(e);
  assert.deepEqual(hovers,["a",null]);
  assert.deepEqual(clicks,[]);
  events.get("pointerdown")(e);
  viewer.graphVisible(true);
  assert.equal(viewer.hit(e),null);
  draw();
  assert.equal(viewer.hit(e),"b");
  assert.equal(labels[0][0],"B");
  assert.ok(strokes.includes("#fff"));
  events.get("pointerup")(e);
  assert.deepEqual(clicks,[]);
  events.get("pointerdown")(e);
  events.get("pointerup")(e);
  assert.deepEqual(clicks,[null]);
  viewer.destroy();
});

test("graph and trails switch independently without changing cloud, view, pin, grid or cameras", t => {
  const {viewer,draw,labels,strokes,events,arcs} = fixture(t);
  let reads = 0;
  const point = [0,0,0,0,78,91,93];
  Object.defineProperty(point,0,{get:()=>{ reads++; return 0; }});
  viewer.setData({
    points:[point],
    paths:[{index:2,points:[[-1,0,0],[1,0,0]]}],
    edges:[{a:[0,-1,0],b:[0,1,0],selected:true}],
    cameras:[{position:[.25,0,0],forward:[1,0,0],index:0,label:"Camera"}]
  });
  viewer.graph({nodes:[{key:"one",label:"A1",side:0,position:[0,0,0],color:"#ffaa00"}],edges:[]});
  viewer.highlight({points:[[0,0,0]],label:"table"});
  events.get("wheel")({deltaY:-90,clientX:150,clientY:80,preventDefault() {}});
  draw();
  const {data,image,panX,panY,zoom} = viewer, before = reads;
  const pin = arcs.find(a=>a[2]===9);
  assert.ok(pin && zoom>1 && panX!==0 && panY!==0);
  for (const [graph,trails] of [[true,false],[false,false],[false,true],[true,true]]) {
    viewer.graphVisible(graph);
    viewer.trailsVisible(trails);
    draw();
    assert.equal(viewer.data,data);
    assert.equal(viewer.image,image);
    assert.equal(reads,before);
    assert.deepEqual([viewer.panX,viewer.panY,viewer.zoom],[panX,panY,zoom]);
    assert.deepEqual(arcs.find(a=>a[2]===9),pin);
    assert.equal(labels.at(-1)[0],"table");
    assert.ok(labels.some(l=>l[0]==="Camera"));
    assert.ok(strokes.includes("#1c2b40"));
    assert.equal(labels.some(l=>l[0]==="A1"),graph);
    assert.equal(strokes.includes("#ffbc69"),trails);
    assert.equal(strokes.includes("#ffda84"),trails);
  }
  viewer.destroy();
});
