"use strict";
// Render measured entity centres, not eSAM masks, world truth or inferred geometry.
function graphScope(state) {
  return JSON.stringify([state.map_generation,Object.entries(Object.fromEntries(
    state.robots.filter(r=>r.session_id).map(r=>[r.robot_id??r.id,r.session_id]))).sort()]);
}
function graphAtState(graph,state) {
  return graph?.schema==="crossmaps_scene_graph_v1" && graph.revision===state.revision &&
    JSON.stringify([graph.generation,Object.entries(graph.sessions||{}).sort()])===graphScope(state);
}
function viewEvidenceText(rows,source) {
  const descriptions={measured:"direct measurement",nearer_surface:"nearer depth at the projected patch",
    compatible_depth:"depth still fits, ID not measured",farther_surface:"farther depth, not proof of removal",
    inconclusive:"depth check inconclusive"};
  const evidence=(rows||[]).filter(r=>(source==="combined"||source===r.robot_id)&&descriptions[r.state]);
  return "Latest retained view: "+(evidence.length ? evidence.map(r=>r.robot_id+": "+descriptions[r.state]).join("; ") :
    "no comparable recent measurement")+".";
}
function mapGraph(graph,state,source,locals,selected) {
  const nodes=[],links=[];
  if(!graphAtState(graph,state))return {nodes,links};
  const target=state.robots.find(r=>(r.robot_id??r.id)===source);
  for(const n of graph.nodes||[]) {
    if(!["shared","local"].includes(n.scope)||(!locals&&n.scope==="local"))continue;
    const g=(n.measured_geometry||[]).find(g=>g.units==="m" && g.captures>0 &&
      (source==="combined"?g.frame==="confirmed_world":g.frame==="local"&&target&&g.robot_id===source&&g.session_id===target.session_id));
    const p=g?.mean_observed_center;
    if(!Array.isArray(p)||p.length!==3||!p.every(Number.isFinite))continue;
    nodes.push({id:n.id,scope:n.scope,p,members:n.members||[],viewEvidence:n.view_evidence||[],captures:n.capture_count,selected:n.id===selected});
  }
  const byId=new Map(nodes.map(n=>[n.id,n]));
  for(const e of graph.edges||[]) {
    if(e.type!=="co_observed"||e.capture_count<2||!byId.has(e.source)||!byId.has(e.target))continue;
    links.push({a:e.source,b:e.target,n:e.capture_count});
  }
  links.sort((a,b)=>b.n-a.n||String(a.a).localeCompare(String(b.a))||String(a.b).localeCompare(String(b.b)));
  return {nodes,links,drawLinks:selected?links.filter(e=>e.a===selected||e.b===selected).slice(0,60):links.slice(0,40)};
}
function drawMapGraph(ctx,graph,vp,w,h,project) {
  if(!ctx||!graph)return [];
  const screen=graph.nodes.map(n=>({...n,xy:project(n.p,vp,w,h)})).filter(n=>n.xy&&n.xy[0]>=0&&n.xy[0]<=w&&n.xy[1]>=0&&n.xy[1]<=h);
  const loc=new Map(screen.map(n=>[n.id,n.xy]));
  ctx.save();ctx.lineWidth=1.1;ctx.strokeStyle=screen.some(n=>n.selected)?"#ebd8a0a6":"#dce6f341";
  ctx.beginPath();for(const e of graph.drawLinks||[])if(loc.has(e.a)&&loc.has(e.b)){ctx.moveTo(...loc.get(e.a));ctx.lineTo(...loc.get(e.b));}ctx.stroke();
  screen.sort((a,b)=>(Number(a.selected)-Number(b.selected))||(Number(a.scope==="shared")-Number(b.scope==="shared")));
  for(const n of screen){const [x,y]=n.xy;ctx.beginPath();
    if(n.scope==="shared"){ctx.moveTo(x,y-6);ctx.lineTo(x+6,y);ctx.lineTo(x,y+6);ctx.lineTo(x-6,y);ctx.closePath();ctx.fillStyle="#ffca60";}
    else{ctx.arc(x,y,3.8,0,2*Math.PI);ctx.fillStyle="#8faaca";}
    ctx.fill();ctx.strokeStyle="#1b2333";ctx.lineWidth=1.3;ctx.stroke();
    if(n.selected){ctx.beginPath();ctx.arc(x,y,9,0,2*Math.PI);ctx.strokeStyle="white";ctx.lineWidth=2;ctx.stroke();
      ctx.font="12px system-ui";ctx.textBaseline="middle";const text=n.scope+" · "+n.id.slice(-8),
        tw=ctx.measureText(text).width+10,tx=Math.max(0,Math.min(w-tw,x+11)),ty=Math.max(10,Math.min(h-10,y-11));
      ctx.fillStyle="#111b29e6";ctx.fillRect(tx,ty-9,tw,18);ctx.fillStyle="#fff";ctx.fillText(text,tx+5,ty);}
  }
  ctx.restore();return screen;
}
function installMapGraph($,read,online,source,viewer) {
  const toggle=$("show-scene-graph"),panel=$("graph-controls"),locals=$("graph-locals"),menu=$("graph-node"),
    status=$("graph-status"),details=$("graph-inspect"),canvas=$("world");
  if(new URLSearchParams(window.location.search).get("graph")==="1")toggle.checked=true;
  let cache=null,scope=null,flight=null,lastTry=-Infinity,current=null,paintKey=null,selected="",down=null;
  function drop(){cache=null;current=null;paintKey=null;selected="";flight?.abort();flight=null;lastTry=-Infinity;
    if(viewer()){viewer().graph=null;viewer().graphHits=[];}
    menu.replaceChildren(new Option("Select a node…",""));details.textContent="";}
  function render(){
    const st=read(),v=viewer();if(!v)return;
    if(!graphAtState(cache,st)){v.graph=null;v.graphHits=[];current=null;paintKey=null;menu.disabled=true;
      details.textContent="";return;}
    const key=JSON.stringify([scope,cache.revision,source(),locals.checked,selected]);
    if(key===paintKey)return;
    current=mapGraph(cache,st,source(),locals.checked,selected);
    const chosen=current.nodes.find(n=>n.id===selected);
    if(!chosen&&selected){selected="";return render();}
    paintKey=key;v.graph=current;v.graphHits=[];
    const sorted=[...current.nodes].sort((a,b)=>(Number(b.scope==="shared")-Number(a.scope==="shared"))||b.captures-a.captures||a.id.localeCompare(b.id));
    menu.replaceChildren(new Option("Select a node…",""),...sorted.map(n=>new Option(n.scope+" · "+n.id,n.id)));
    menu.value=selected;menu.disabled=!sorted.length;
    status.textContent=sorted.length+" positioned nodes · "+(current.drawLinks||[]).length+" of "+current.links.length+" co-observation edges drawn.";
    details.textContent=chosen?chosen.scope+" "+chosen.id+" · "+chosen.captures+" captures · "+
      chosen.members.map(m=>m.robot_id+" / "+m.local_id).join(", ")+" · "+current.links.filter(e=>e.a===chosen.id||e.b===chosen.id).length+" co-observed neighbors. "+viewEvidenceText(chosen.viewEvidence,source()):
      "Gold diamonds: shared. Blue dots: local. Lines mean seen together in at least two captures, not touching. Click a node or use Inspect.";
  }
  function refresh(){
    panel.hidden=!toggle.checked;
    const st=read(),v=viewer();if(!toggle.checked||!online()||!v?.gl){
      if(cache||flight||current)drop();
      if(toggle.checked)status.textContent=online()?"3-D rendering unavailable. Use Inspect scene graph below.":"Coordinator disconnected.";
      return;
    }
    const k=graphScope(st);if(scope!==k){drop();scope=k;}
    render();if(current||flight||performance.now()-lastTry<900)return;
    status.textContent="Updating graph for the current map…";menu.disabled=true;
    const controller=new AbortController();flight=controller;lastTry=performance.now();
    const t=setTimeout(()=>controller.abort(),12000);
    fetch("/api/scene-overlay",{cache:"no-store",signal:controller.signal}).then(async r=>{
      if(!r.ok)throw new Error("Map changing or busy; retrying.");return r.json();
    }).then(g=>{
      if(flight!==controller||!toggle.checked||!online()||graphScope(read())!==k)return;
      // A result can arrive one coordinator poll early; retain only within this session.
      cache=g;render();
    }).catch(()=>{if(flight===controller)status.textContent="Graph not available yet; retrying.";}).finally(()=>{
      clearTimeout(t);if(flight===controller)flight=null;});
  }
  function select(id){selected=id;paintKey=null;render();}
  toggle.addEventListener("change",()=>{if(!toggle.checked)drop();refresh();});
  locals.addEventListener("change",()=>{paintKey=null;refresh();});
  menu.addEventListener("change",()=>select(menu.value));
  canvas.addEventListener("pointerdown",e=>{down=[e.clientX,e.clientY];});
  canvas.addEventListener("pointerup",e=>{
    if(!down||!toggle.checked||!current||Math.hypot(e.clientX-down[0],e.clientY-down[1])>4){down=null;return;}
    down=null;const b=canvas.getBoundingClientRect(),x=e.clientX-b.left,y=e.clientY-b.top;
    let best=null,dist=10;for(const hit of viewer()?.graphHits||[]){const d=Math.hypot(hit.xy[0]-x,hit.xy[1]-y);if(d<=dist){best=hit;dist=d;}}
    if(best)select(best.id);
  });
  return {refresh};
}
if(typeof module!=="undefined")module.exports={graphScope,graphAtState,mapGraph,drawMapGraph,viewEvidenceText};
