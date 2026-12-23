"use strict";

const titles = {CL:"Cache only",V:"Colour check",P:"Pose + depth",G:"Object layout",S:"Layout + defer",
  J:"Part matches",K:"Parts + defer",
  D:"Deduplicate",F:"Planes",O:"Objects",T:"Dedup + defer",L:"Planes + defer",H:"Objects + defer",
  I:"Parts first · Original",Y:"Parts first · Original + defer",
  N:"Parts first · Objects",B:"Parts first · Objects + defer",
  HG:"Hungarian",HD:"Hungarian + defer",GC:"Graph-consistent",GD:"Graph-consistent + defer",
  U:"Two images",W:"Colour check",X:"Check + defer"};
const competition = ["HG","HD","GC","GD"];
const assignment = {N:"N",B:"N",HG:"HG",HD:"HG",GC:"GC",GD:"GC"};
const independent = ["I","Y","N","B",...competition];
const grouped = ["D","F","O","T","L","H",...independent];
const capped = ["CL","V","P","G","S","J","K",...grouped], open = ["U","W","X"];
const control = {J:"G",K:"S",D:"J",F:"J",O:"J",T:"K",L:"K",H:"K",I:"J",Y:"K",N:"O",B:"H",
                 HG:"N",HD:"B",GC:"N",GD:"B"};
const available = (data,policies)=>policies.filter(k=>data.events[k] && data.arms[k]);
function chosenArm(data,method,scene){
  const choices=available(data,[...capped,...open]);
  const preferred=scene.startsWith("2026")?["GD","HD","B","Y","H","K","S"]:["GC","HG","N","I","O","J","G"];
  return [method,...preferred].find(k=>choices.includes(k))??choices[0];
}
const labels = {failed:"No fit",alone:"Single fit",confirmed:"Confirmed",later:"Used later",rejected:"Rejected",deferred:"Deferred"};
const tones = {failed:"#73829a",alone:"#78aeff",confirmed:"#5ad7ce",later:"#b59afe",rejected:"#ff8e97",deferred:"#ffbc69"};
const used = e=>e.state==="confirmed" || e.state==="later";
const slot = e=>e.q+":"+e.peer+":"+e.order;

function slots(data) {
  return Object.fromEntries(Object.entries(data.events).map(([k,arr])=>[k,new Map(arr.map((e,i)=>[slot(e),i]))]));
}

function entries(arr, filter, base, indices) {
  return arr.flatMap((e,i)=>{
    const alt=base[indices.get(slot(e))];
    const keep={all:true, fit:e.state!=="failed",used:used(e),
      blocked:e.state==="deferred"||e.state==="rejected",
      changed:!!alt&&(alt.t!==e.t||alt.state!==e.state)};
    return keep[filter]?[i]:[];
  });
}

function example(scene, arr, frames) {
  const first = (...rules)=>rules.map(rule=>arr.findIndex(rule)).find(n=>n>=0)??0;
  const armchair = e=>frames[e.q].id==="rover_b_00320" && frames[e.t].id==="rover_c_00200";
  const reject = e=>e.state==="rejected";
  const wait = e=>e.state==="deferred";
  const proof = e=>e.state==="confirmed";
  if(scene.startsWith("twin_")) return first(proof,reject,wait,used);
  if(scene.startsWith("2026")) return first(wait,proof,used);
  return first(armchair,proof,used,e=>e.context);
}

// Recording-level audit, independent of the selected replay and timeline.
function showFunnel($,funnel){
  const box=$("funnel");
  box.open=false;box.hidden=!funnel;
  if(!funnel)return;
  const stages=(id,labels,counts)=>$(id).replaceChildren(...labels.map((label,i)=>{
    const item=document.createElement("li"), count=document.createElement("b");
    item.textContent=label;count.textContent=counts[i].toLocaleString();
    item.append(count);
    return item;
  }));
  const {total,queries,measured,possible,exact,observations}=funnel;
  $("query-total").textContent=total.toLocaleString()+" query–peer opportunities · Each stage requires ≥1 correct RGB-D fit (10 cm / 5°)";
  stages("query-stages",["Available","Affordable","Reachable","Paid correct","Retained","Corroborated"],queries);
  $("query-coverage").textContent=measured.toLocaleString()+" / "+possible.toLocaleString()+" directed pairs measured. "+
    (exact?"":"Before payment, only known fits count. Unmeasured alternatives are unknown. ")+
    "Corroborated includes later proofs.";
  $("observation-audit").hidden=!observations;
  if(!observations)return;
  $("observation-total").textContent="Separate audit · "+observations.checks.toLocaleString()+" fixed camera placements";
  stages("observation-stages",["Visible","Dominant","Native","Peer compact","Affinity ≥ 0.09","Assigned"],observations.stages);
  $("observation-scope").textContent=(observations.kind==="object"?
    "Shared physical objects, excluding architecture":"Shared categories only, not physical identity")+
    ". Each counts once per placement. Visible ≥0.075% in both views; dominant ≥80% purity. Native excludes auxiliary masks.";
}

// A hit identifies one observation, not every segment sharing a short ID.
// Use the very same camera-to-display transform as its surrounding cloud.
function searchHighlight(pin,camera){
  const T=camera?.transform;
  if(!T||!pin)return null;
  const rows=T.slice(0,3);
  return {
    points:pin.hit.points.map(([x,y,z])=>rows.map(r=>r[0]*x+r[1]*y+r[2]*z+r[3])),
    forward:rows.map(r=>r[2]),
    label:pin.term+" · "+(pin.hit.owner?.startsWith("mask:")?"M":"P")+pin.hit.part.split(":").at(-1)
  };
}

function graphHit(report,key,event){
  if(!report||!key)return null;
  const local=report.locals.find(s=>s.key===key);
  const [index,end]=key.split(":").map(Number);
  const side=local?.side??end;
  const row=local??report.pairs[index]?.sides[side];
  if(!row)return null;
  return {key,side,term:"Entity",hit:{frame:side?event.t:event.q,part:row.part??row.id,owner:row.owner,points:row.points}};
}

function entityView(trace,robots,method){
  const colors=["#54edd4","#c899ff","#ffbd51","#ff7b99"];
  const agent=i=>robots[i].replace(/^rover_/,"").toUpperCase();
  const tag=(id,aux)=> (aux?"M":"P")+id.split(":").at(-1);
  const groups=rows=>rows.map(g=>({...g,label:agent(g.robot),color:colors[g.robot%colors.length],
    parts:g.parts.map(p=>tag(p.id,p.aux))}));
  const endpoint=p=>agent(p.robot)+" · "+tag(p.part,false);
  // Group repeats by the full, agent-scoped handles, even if the query
  // direction flipped. Short part numbers are only display labels.
  const pairs=new Map();
  for(const {query,peer,check} of trace.links){
    const key=JSON.stringify([query,peer].map(p=>JSON.stringify([p.robot,p.part])).sort());
    if(!pairs.has(key))pairs.set(key,{a:endpoint(query),b:endpoint(peer),checks:[]});
    pairs.get(key).checks.push(check);
  }
  const view={method,connected:trace.connected,groups:groups(trace.groups),
    links:[...pairs.values()].sort((a,b)=>b.checks.length-a.checks.length)};
  // A trace can span multiple IDs and auxiliary masks. Each ID has its own
  // measured samples; never reuse the pooled trace or infer from a short ID.
  if(trace.shared)view.shared={count:trace.shared.count,entities:trace.shared.entities.map(row=>({
    ...row,method,connected:trace.connected,groups:groups(row.groups),links:[]
  }))};
  return view;
}

function seedIdentity(view){
  const own=view.shared?.entities.filter(row=>row.seed);
  return own?.length===1?own[0].id:null;
}

function displayedEntity(pin){
  return pin.sharedId==null?pin.entity:pin.entity.shared?.entities.find(row=>row.id===pin.sharedId);
}

function entityHighlight(pin,robot){
  const view=displayedEntity(pin);
  const groups=view?.groups.filter(g=>robot==null||g.robot===robot);
  if(!groups?.length)return null;
  const label=(view.id??pin.term)+" · "+groups.map(g=>g.label).join(" + ");
  return {groups,label,points:groups.flatMap(g=>g.points),forward:pin.forward};
}

function init() {
  const $=id=>document.getElementById(id);
  const viewer=new InspectionCloud($("cloud"));
  const canvases=[$("left"),$("right")];
  const options=new URLSearchParams(location.search);
  const identityMethod=$("identity-method");
  identityMethod.value=options.get("identity")==="memory"?"memory":"entity";
  const graph=new InspectionGraph.Overlay(viewer,()=>drawImages());
  let graphOn=options.get("graph")==="1", preferProposal=true;
  const mapGraph=$("map-graph"), mapTrails=$("map-trails");
  mapGraph.checked=options.get("overlay")!=="0";
  mapTrails.checked=options.get("trails")!=="0";
  let cloudView=null;
  function updateOverlays(){
    const canShowGraph=graphOn&&graph.data&&cloudView&&!cloudView.single;
    const showGraph=!!canShowGraph&&mapGraph.checked;
    mapGraph.parentElement.hidden=!canShowGraph;
    mapTrails.parentElement.hidden=cloudView?.mode!=="team";
    viewer.graphVisible(showGraph);
    viewer.trailsVisible(mapTrails.checked);
    if(!cloudView)return;
    const {caption,mode,single}=cloudView;
    const hint=showGraph&&graph.data.pairs.length?" · Solid links: within view. Dashed: across views.":
      single?"":" · Drag to orbit, scroll to zoom.";
    text("cloud-caption",caption+(mode==="team"&&mapTrails.checked?" · Trails and corroborated fits":"")+hint);
  }
  mapGraph.onchange=mapTrails.onchange=()=>{updateOverlays();syncURL();};
  const graphMode=()=>{
    $("graph").setAttribute("aria-pressed",String(graphOn));
    $("graph-panel").hidden=!graphOn;
    $("space").options[1].disabled=!graph.data?.ranked;
    if($("space").value!=="team"){
      $("space").value=graph.data?.ranked&&preferProposal?"proposal":"pair";
    }
  };
  const text=(id,value)=>{$(id).textContent=value;};
  const btn=(name,action)=>{
    const b=document.createElement("button");
    b.textContent=name; b.onclick=action; return b;
  };
  const crumb=(name,color)=>{
    const span=document.createElement("span");
    span.textContent=name; if(color)span.style.color=color;
    return span;
  };
  const request=async (path,signal)=>{
    const res=await fetch("/api/inspect/"+path,{signal});
    if(!res.ok)throw Error("Replay unavailable. Check that the camera files and original E30 results are present.");
    return res.json();
  };
  let scene, arm, data, methods, competing, lookup, list=[], current, images, pair, color="rover";
  let groups, preferredLayer=options.get("layer"), firstView=true;
  const groupView=()=>groups&&$("layer").value==="groups";
  function syncURL(){
    const params=new URLSearchParams({scene,arm,check:String(current+1),...(graphOn?{graph:1}:{})});
    if(!mapGraph.checked)params.set("overlay","0");
    if(!mapTrails.checked)params.set("trails","0");
    if(identityMethod.value==="memory")params.set("identity","memory");
    if(graph.data?.rule&&graph.data.rule!==graph.data.actual)params.set("preview",graph.data.rule);
    if(groupView()){
      const focus=groups.pinned();
      if(focus)params.set("focus",focus);
      if(groups.stage!==groups.method)params.set("stage",groups.stage);
      if(!grouped.includes(arm))params.set("layer","groups");
    }
    const query="?"+params;
    if(location.search!==query)history.replaceState(null,"",query);
  }
  let timer, sceneRequest, pairRequest, mapRequest, mapCache, lastMap, generation=0;
  const group=()=>available(data,capped.includes(arm)?capped:open);
  const events=()=>data.events[arm];
  const describe=i=>{
    const f=data.frames[i];
    return data.robots[f.robot].replace("rover_","").toUpperCase()+" · "+f.time.toFixed(2)+" s";
  };
  let searchPin=null, graphPin=null, cloudRender=0;
  const currentPin=()=>searchPin??graphPin;
  function displayEntity(pin){
    entity.show(displayedEntity(pin),pin.robot,pin.entity.shared);
    viewer.highlight(entityHighlight(pin,pin.robot));
  }
  const entity=InspectionSearch.entityControls($,whole=>{
    const pin=currentPin();
    if(!pin)return;
    stop();
    pin.whole=whole;
    pin.robot=null;
    pin.sharedId=null;
    if(whole)$("space").value="team";
    renderCloud();
  },robot=>{
    const pin=currentPin();
    if(!pin?.whole||!pin.entity)return;
    pin.robot=robot;
    displayEntity(pin);
  },id=>{
    const pin=currentPin();
    if(!pin?.whole||!pin.entity?.shared?.entities.some(row=>row.id===id))return;
    pin.sharedId=id;
    pin.robot=null;
    displayEntity(pin);
    viewer.focusHighlight();
  });
  function resetGraphPin(){
    graphPin=null;
    entity.hide();
    viewer.highlight(null);
    $("search-recenter").hidden=!searchPin;
  }
  graph.onSelection=key=>{
    if(searchPin||!data)return;
    const expanded=graphPin?.whole;
    resetGraphPin();
    graphPin=graphHit(graph.data,key,events()[current]);
    if(graphPin)entity.segment();
    if(expanded)renderCloud();
  };
  function clearSearchPin(){
    const old=searchPin;
    searchPin=null;
    resetGraphPin();
    $("work").classList.remove("solo");
    if(!data||!old)return;
    if(!events().length){$("work").hidden=true;return;}
    if(old.key&&graph.selected===old.key)graph.select(old.key);
    drawImages();
    renderCloud();
  }
  function pinNode(pin){
    if(!pin||pin.solo||!search.active(pin.hit))return;
    pin.key=InspectionSearch.graphKey(graph.data,pin.side,pin.hit.part);
    if(pin.key&&graph.selected!==pin.key)graph.select(pin.key);
  }
  const search=InspectionSearch.install($,describe,events,(hit,check,term)=>{
    stop();
    if(searchPin?.key&&graph.selected===searchPin.key)graph.select(searchPin.key);
    searchPin={hit,side:check?.side,term,solo:!check,whole:true};
    resetGraphPin();
    $("work").hidden=false;
    $("work").classList.toggle("solo",!check);
    if(!check){renderCloud();return;}
    preferProposal=true;
    $("filter").value="all";
    filter(check.index,searchPin);
  },clearSearchPin);
  $("search-recenter").onclick=()=>viewer.focusHighlight();
  const notice=s=>{text("message",s); $("message").hidden=!s;};
  function stop() { clearTimeout(timer); timer=null; text("play","Play"); }
  function controls(){
    const at=list.indexOf(current);
    $("prev").disabled=at<=0; $("next").disabled=at>=list.length-1;
    $("play").disabled=list.length<2;
    $("scrub").max=Math.max(0,list.length-1);
    $("scrub").value=Math.max(at,0);
    text("counter","Check "+(current+1)+" / "+events().length+(list.length===events().length?"":" · "+(at+1)+" of "+list.length));
  }

  async function load(name,method,n) {
    stop(); generation++; pairRequest?.abort(); mapRequest?.abort(); sceneRequest?.abort();
    resetGraphPin();
    const req=sceneRequest=new AbortController();
    scene=name; data=null; lastMap=null; mapCache=null;
    $("shared-total").hidden=true;
    search.recording(null);
    showFunnel($,null);
    graph.clear();
    $("work").hidden=true; $("policy").disabled=true;
    notice("Checking recording…");
    try {
      const result=await request(name+"/index",req.signal);
      if(req.signal.aborted)return;
      data=result; lookup=slots(data);
      showFunnel($,data.funnel);
      $("part-help").hidden=$("scope-help").hidden=!available(data,Object.keys(control)).length;
      $("group-help").hidden=$("group-key").hidden=!available(data,grouped).length;
      $("discovery-help").hidden=!available(data,independent).length;
      competing=available(data,competition).length>0;
      $("assignment-help").hidden=!competing;
      methods=competing?{...titles,N:"Greedy · Objects",B:"Greedy · Objects + defer"}:titles;
      $("policy").replaceChildren();
      for (const [arms,title] of [[capped,"Same budget · 128 KiB per view per peer"],[open,"Uncapped stress test"]]){
        const g=document.createElement("optgroup"); g.label=title;
        for(const k of available(data,arms)){
          const prefix=arms===open?"Uncapped":competition.includes(k)?"E34":independent.includes(k)?"E33":grouped.includes(k)?"E32":control[k]?"E31":"";
          g.append(new Option((prefix?prefix+" · ":"")+methods[k],k));
        }
        if(g.children.length)$("policy").append(g);
      }
      text("provenance",name.startsWith("room")?"Aria · Recorded RGB, reference depth · Independent captures":
        name.startsWith("twin_")?"Gazebo · Different rooms · Negative control":
        name.startsWith("2026")?"Gazebo · Recorded maze drive":"Replica · Rendered RGB-D");
      const chosen=chosenArm(data,method,name);
      $("policy").disabled=false;
      $("work").hidden=false;
      setMethod(chosen,n);
      search.recording(scene);
      if(method&&chosen!==method)notice("Requested method unavailable for this recording. Showing "+methods[chosen]+".");
    } catch(err){ if(!req.signal.aborted)notice(err.message); }
  }
  function showIdentityCount(){
    const info=data.arms[arm];
    identityMethod.parentElement.hidden=info.memoryCount==null;
    const count=identityMethod.value==="memory"?info.memoryCount:info.sharedCount;
    $("shared-total").hidden=count==null;
    if(count!=null)text("shared-total",count.toLocaleString()+" confirmed shared ID"+(count===1?"":"s"));
  }
  identityMethod.onchange=()=>{
    if(!data)return;
    stop();showIdentityCount();syncURL();
    const pin=currentPin();
    if(!pin)return;
    pin.entity=pin.robot=pin.sharedId=null;
    if(pin.whole)renderCloud();
  };
  function setMethod(k,n) {
    stop();search.deselect();resetGraphPin();
    arm=k; $("policy").value=k;
    showIdentityCount();
    const arr=events();
    $("filter").value="all";
    $("filter").options[4].textContent=capped.includes(k)?"Changed vs. cache":"Changed vs. two images";
    $("filter").options[4].disabled=k===group()[0];
    $("filter").options[5].hidden=$("filter").options[5].disabled=!lookup[control[k]];
    if(control[k])$("filter").options[5].textContent="Changed vs. "+methods[control[k]];
    filter(Number.isInteger(n)&&arr[n]?n:example(scene,arr,data.frames));
  }
  function switchArm(k) {
    const event=events()[current], j=event?lookup[k].get(slot(event)):null;
    setMethod(k,j);
    if(event&&j==null) notice("This query slot was not checked under that budget. Showing another example.");
  }

  function filter(n,pin){
    stop();
    const compare=$("filter").value==="control"&&control[arm];
    const base=compare||group()[0], arr=events();
    list=entries(arr,compare?"changed":$("filter").value,data.events[base],lookup[base]);
    if(!list.length && arr.length){
      $("filter").value="all"; list=arr.map((_,i)=>i);
      drawTimeline(); show(list.includes(current)?current:list[0]);
      notice("No checks match that filter. Showing all checks."); return;
    }
    if(!arr.length){
      generation++;
      $("work").hidden=true;
      notice("No checks were purchased for this clip under this method. Try the uncapped comparison.");
      return;
    }
    $("work").hidden=false;
    drawTimeline(); show(list.includes(n)?n:list[0],pin);
  }
  function drawTimeline() {
    const strip=$("ticks"), ctx=strip.getContext("2d");
    strip.width=Math.max(list.length*3,1800); strip.height=48;
    const step=strip.width/list.length, counts={};
    list.forEach((v,i)=>{
      const state=events()[v].state;
      counts[state]=(counts[state]||0)+1;
      ctx.fillStyle=tones[state];
      const h=state==="failed"?16:state==="alone"?28:44;
      ctx.fillRect(i*step,24-h/2,Math.max(1,step-1),h);
    });
    $("legend").replaceChildren(...Object.keys(labels).filter(k=>counts[k]).map(k=>crumb("■ "+labels[k]+"  "+counts[k],tones[k])));
  }

  function explain(e) {
    const c=e.context, w=c?.witness;
    text("verdict",labels[e.state]); $("verdict").style.color=tones[e.state];
    $("steps").replaceChildren(crumb("Paid check "+(e.order+1)),"→",crumb(c?"RGB-D fit":"No RGB-D fit"),
      ...(c?["→",crumb(c.veto?"Withheld":"Passed context"),"→",crumb(used(e)?"Used in map":"Not used",tones[e.state])]:[]));
    const message={
      confirmed:"An earlier, independent camera pair supported this placement.",
      later:"This fit was not enough on its own. A later pair corroborated it.",
      alone:"No independent pair confirmed this fit.",
      failed:"The selected views did not yield a usable geometric fit.",
      rejected:"Context contradicted the fit.",
      deferred:"Evidence was too ambiguous to confirm this placement."
    };
    const reasons={planar_only:"Two planes explain at least 92% of the aligned samples in both directions.",
      chroma_conflict:"Matching surfaces have a broad colour disagreement in both directions.",
      pattern_conflict:"Contrasting patterns disagree in both directions.",
      unilateral_pattern:"A pattern disagrees in only one projection."};
    const detail=w?(" "+(w.reason==="sparse"?"Too few matched samples for both checks.":
      (reasons[w.reason]||""))+" Two-plane support: "+Math.round(w.planar_fraction*100)+"% · Colour conflict span: "+w.span_m.toFixed(2)+" m."):"";
    const base=lookup[control[arm]]?control[arm]:group()[0], alt=data.events[base][lookup[base].get(slot(e))];
    let change="";
    if(alt&&base!==arm){
      if(alt.t!==e.t) change=methods[base]+" picked "+describe(alt.t)+" instead. ";
      else if(alt.state!==e.state) change=methods[base]+" on this same pair: "+labels[alt.state].toLowerCase()+". ";
    }
    text("reason",change+message[e.state]+detail);
    $("proof").replaceChildren();
    if(e.other.length){
      $("proof").append(crumb("Corroborating checks"),...e.other.slice(0,4).map(n=>btn("#"+(n+1),()=>filter(n))));
      if(e.other.length>4)$("proof").append("+"+(e.other.length-4)+" more");
    }
    text("budget",(capped.includes(arm)?"Capped":"Uncapped")+" · Paid check "+(e.order+1));
    const alternative=k=>{
      const other=data.events[k][lookup[k].get(slot(e))];
      const b=btn("",()=>switchArm(k));
      b.setAttribute("aria-pressed",String(k===arm));
      b.append(crumb(methods[k]),crumb(other?describe(other.t):"—"),crumb(other?labels[other.state]:"Not checked",tones[other?.state]));
      return b;
    };
    $("alternatives").replaceChildren(...group().map(alternative));
    const replay=graphOn&&competing&&assignment[arm];
    $("replay-title").hidden=$("replay-choices").hidden=!replay;
    if(replay){
      text("replay-title","Recorded replay · "+methods[arm]);
      const peers=arm===assignment[arm]?["N","HG","GC"]:["B","HD","GD"];
      $("replay-buttons").replaceChildren(...available(data,peers).map(alternative));
    }
    const r=data.arms[arm];
    text("scores",data.frames.length+" captures · "+r.checks+" checks · "+r.proofs+" proofs · "+r.wrong+" wrong · "+r.unknown+" unscored"+
      (r.rmse==null?"":" · "+(scene.startsWith("2026")?"Camera":"Team")+" RMSE "+(r.rmse*100).toFixed(2)+" cm"));
    const colors=["#6b9bfe","#5ad7ce","#b59afe","#ffbc69"];
    const mb=v=>(v/1e6).toFixed(v<10000?4:2)+" MB";
    const wire=Object.entries(r.wire);
    $("traffic").replaceChildren(...wire.map(([,bytes],i)=>{
      const b=document.createElement("span"); b.style.flex=String(bytes); b.style.backgroundColor=colors[i];return b;
    }));
    $("traffic-label").replaceChildren("Transferred "+mb(r.bytes)+"   ", ...wire.map(([key,v],i)=>crumb(" · "+key+" "+mb(v),colors[i])));
  }

  function drawImages(cursor) {
    if(!pair||!images)return;
    const mode=$("layer").value, hits=pair.rays?.uv||[];
    if(groupView()){groups.update();syncURL();}
    let closest, dist=.05, local;
    if(cursor){
      const offset=cursor.side*2;
      if(mode==="parts"){
        for(const part of pair.parts[cursor.side]){
          for(const [x,y] of part.uv){
            const d=Math.hypot(x-cursor.x,y-cursor.y);
            if(d<dist){dist=d;local=part;}
          }
        }
      } else {
        for(const point of hits){
          const d=Math.hypot(point[offset]-cursor.x,point[offset+1]-cursor.y);
          if(d<dist){dist=d;closest=point;}
        }
      }
    }
    canvases.forEach((canvas,i)=>{
      const ctx=canvas.getContext("2d"), image=images[i], w=image.width, h=image.height;
      if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;}
      ctx.drawImage(image,0,0);
      if(groupView())groups.paint(ctx,i,w);
      if(mode==="parts"){
        pair.parts[i].forEach((part,j)=>{
          ctx.fillStyle="hsl("+((j*137+i*71)%360)+" 91% 61%)";
          const size=local===part?6:3;
          if(local&&i===cursor.side&&part!==local)ctx.globalAlpha=.22;
          for(const [x,y] of part.uv)ctx.fillRect(x*w-size/2,y*h-size/2,size,size);
          ctx.globalAlpha=1;
          if(local===part)InspectionGraph.outline(ctx,InspectionCloud.hull(part.uv.map(([x,y])=>[x*w,y*h])),"#54edd4",w/440);
        });
      }
      if(mode==="depth"){
        ctx.fillStyle="#67ffe3ba";
        for(const p of hits)ctx.fillRect(w*p[2*i]-1,h*p[2*i+1]-1,3,3);
      }
      if(closest) {
        const x=closest[2*i]*w,y=closest[2*i+1]*h;
        ctx.beginPath();ctx.arc(x,y,w*.022,0,Math.PI*2);
        ctx.strokeStyle="#07091a";ctx.lineWidth=7;ctx.stroke();
        ctx.strokeStyle="#fff";ctx.lineWidth=3;ctx.stroke();
        ctx.fillStyle="#ffb02e";ctx.fillRect(x-3,y-3,6,6);
      }
      if(graph.data&&!search.selected())graph.paint(ctx,i,w,!!groupView());
    });
    if(search.selected()&&mode==="rgb"){
      text("guide","Original camera views · Inspect search results in 3D.");
      return;
    }
    const rule=graph.data?.rule;
    const prefix=rule?InspectionGraph.rules[rule]+(rule===graph.data.actual?"":" preview only")+" · ":"";
    if(groupView()){
      let hint="Preview these frames or switch Method to compare decisions.";
      if(rule)hint="Same cameras & pose.";
      else if(!graphOn&&competing&&assignment[arm])hint="Open Scene graph to compare Greedy, Hungarian and Graph-consistent.";
      else if(!graphOn&&independent.includes(arm))hint="Open Scene graph for independent part matches and parent votes.";
      text("guide",prefix+"Local colours · P part, M non-voting mask, E owner, G new group. "+
        (graph.data?"# links matched parts. ":"")+hint);
      return;
    }
    if(graph.data&&mode==="rgb"){
      text("guide",prefix+graph.caption());
      return;
    }
    text("guide",prefix+(mode==="parts"?(local?"Local part "+local.id+" · Owner "+(local.owner??"unassigned")+" · "+local.count+" samples":
      pair.parts.map(a=>a.length).join(" / ")+" recorded parts. Hover to inspect. Colours are local to each view, not shared IDs."):
      !hits.length?"No registered depth samples for this pair.":
      pair.rays.count.toLocaleString()+" depth-consistent samples. Point at either view to see the same surface under this fit."));
  }
  function over(msg){
    $("overlay").hidden=!msg; text("overlay",msg);
  }
  async function renderCloud(){
    const render=++cloudRender, gen=generation, pin=currentPin();
    if(!pair&&!pin?.solo)return;
    const e=events()[current], connected=data.arms[arm].connected;
    const mode=pin?.solo||pin?.whole?(connected?"team":"local"):$("space").value;
    const fresh=()=>render===cloudRender&&gen===generation&&pin===currentPin();
    let payload, caption;
    cloudView=null;
    if(pin?.whole)entity.loading();
    else if(pin)entity.segment();
    viewer.highlight(null);
    viewer.graph(null);
    if(pin&&(mode==="local"||mode==="team"&&!connected||mode==="pair"&&!pair.cloud)){
      over("Opening local 3D view…");
      try{payload=await request(scene+"/local/"+pin.hit.frame);}
      catch(err){if(fresh()){over("Local 3D view unavailable.");if(pin.whole)entity.error();}return;}
      if(!fresh())return;
      caption="Local 3D · "+describe(pin.hit.frame)+(pin.solo?" · No check for this capture":" · No placement in this space");
      graph.place("local");
    }else if(mode==="proposal"&&graph.data?.cloud){
      payload=graph.data.cloud;
      caption="Predicted placement from earlier fits · Before verification";
    }else if(mode!=="team"){
      if(!pair.cloud){
        over("No geometric fit for this pair.");text("cloud-caption","No measured transform. Try another check.");return;
      }
      payload=pair.cloud;
      caption=(e.context?.veto?"Withheld fit":"Pair geometry")+" · "+pair.distance.toFixed(2)+" m apart · "+Math.round(pair.angle)+"° between viewing directions";
    } else {
      if(!data.arms[arm].connected){
        over("No connected team map.");text("cloud-caption","Disconnected trajectories cannot share one coordinate frame.");return;
      }
      const key=scene+"/"+arm;
      if(mapCache?.key!==key){
        over("Building final map…");
        mapRequest?.abort();
        mapRequest=new AbortController();
        mapCache={key,promise:request(scene+"/map/"+arm,mapRequest.signal)};
      }
      let m;
      try{m=await mapCache.promise;}
      catch(err){
        if(mapCache?.key===key&&fresh()){
          mapCache=null;over("Map unavailable");
          if(pin?.whole)entity.error();
        }
        return;
      }
      if(!fresh())return;
      const edges=events().filter(used).map(v=>({a:m.poses[v.q].position,b:m.poses[v.t].position,selected:!pin?.solo&&v===e}));
      const cameras=pin?.solo?[m.poses[pin.hit.frame]]:[m.poses[e.q],m.poses[e.t]];
      payload={points:m.points,paths:m.paths,cameras,edges};
      caption=pin?.solo?"Final map · "+describe(pin.hit.frame)+" · No check for this capture":
        "End of run · Cameras mark the selected views";
    }
    const single=payload.cameras.length===1;
    cloudView={caption,mode,single};
    over("");updateOverlays();
    viewer.setData(payload);
    if(!single){
      graph.place(mode);
      if(groupView())groups.place();
    }
    const key=scene+"/"+arm+"/"+mode;
    if(pin){
      const camera=payload.cameras[single?0:pin.side];
      const segment=searchHighlight(pin,camera);
      $("search-recenter").hidden=false;
      if(pin.whole){
        pin.forward=segment.forward;
        try{
          if(!pin.entity){
            const {frame,part}=pin.hit;
            const path=scene+"/"+identityMethod.value+"/"+arm+"/"+frame+"/"+encodeURIComponent(part);
            const trace=await request(path,pairRequest?.signal);
            if(!fresh())return;
            pin.entity=entityView(trace,data.robots,methods[arm]);
            pin.sharedId=seedIdentity(pin.entity);
          }
          displayEntity(pin);
        }catch(error){
          if(!fresh())return;
          entity.error();
          viewer.highlight(segment);
        }
      }else viewer.highlight(segment);
      viewer.focusHighlight();
    }else if(mode!=="team")viewer.facePair();
    else if(lastMap!==key)viewer.top();
    lastMap=key;
  }
  async function imageFrom(url,signal){
    const res=await fetch(url,{signal});
    if(!res.ok)throw Error("Capture unavailable.");
    return createImageBitmap(await res.blob());
  }

  async function show(n,pin){
    // A pin belongs to one pair, even if a different check has the same
    // numeric part suffix. Retain it only on entry or a graph toggle.
    const prior=new URLSearchParams(location.search);
    if(!pin){search.deselect();resetGraphPin();}
    const preserve=!pin&&(firstView||(prior.get("scene")===scene&&prior.get("arm")===arm&&Number(prior.get("check"))===n+1));
    firstView=false;
    const focus=preserve?prior.get("focus"):null, stage=preserve?prior.get("stage"):null;
    current=n; controls(); notice("");
    const gen=++generation, e=events()[n], base="/api/inspect/"+scene+"/camera/";
    pairRequest?.abort(); pairRequest=new AbortController();
    const signal=pairRequest.signal;
    if(images)images.forEach(img=>img.close());
    images=null;pair=null;groups=null;
    $("groups").style.visibility="hidden";
    $("assignments").hidden=true;
    $("assignment-table").replaceChildren();
    cloudView=null;
    graph.clear();graphMode();updateOverlays();
    over("Loading pair…");
    [e.q,e.t].forEach((idx,i)=>{
      const tag=$(i?"target":"query");
      tag.className="agent"+data.frames[idx].robot;
      tag.textContent=(i?"Peer ":"Query ")+describe(idx);
      tag.title=data.frames[idx].id;
      canvases[i].getContext("2d").clearRect(0,0,canvases[i].width,canvases[i].height);
    });
    text("guide","Opening captures…");text("cloud-caption","");
    explain(e);
    syncURL();
    try{
      const [info,trace,...pics]=await Promise.all([request(scene+"/pair/"+arm+"/"+n,signal),
        graphOn?request(scene+"/graph/"+arm+"/"+n,signal).catch(()=>null):null,
        imageFrom(base+e.q,signal),imageFrom(base+e.t,signal)]);
      if(gen!==generation){pics.forEach(img=>img.close());return;}
      images=pics;pair=info;
      const localGroups=()=>info.trees&&InspectionGroups.stageOf[arm]?
        new InspectionGroups.Preview(info,images,arm,graph,drawImages):null;
      if(trace){
        const parts=grouped.includes(arm)&&info.trees?info.parts.map((rows,i)=>{
          const {owners,aux}=info.trees[i], groupedOwners=owners[InspectionGroups.stageOf[arm]];
          return rows.map(p=>aux.includes(p.id)?p:{...p,owner:groupedOwners[p.id]});
        }):info.parts;
        const display=(report,query)=>{
          // A preview replaces only the overlay. Rebuild group links from
          // the new pairs; numeric graph keys are not stable across rules.
          const switching=!!graph.data, space=graph.space, stage=groups?.stage;
          const pin=query==null?groups?.pinned():"0:"+query;
          if(switching){stop();if(!searchPin)resetGraphPin();graph.clear();}
          const baseline=report.rule?(report.rule==="N"?"Objects":"Greedy"):
            independent.includes(arm)?methods[control[arm]]:null;
          graph.load(report,images,parts,!!control[arm],grouped.includes(arm),baseline);
          if(switching){
            groups=localGroups();
            if(space)graph.place(space);
            groups?.restore(stage,pin);
            pinNode(searchPin);
            drawImages();syncURL();
          }
        };
        if(trace.assignments&&assignment[arm]){
          InspectionGraph.comparison(trace,assignment[arm],preserve?prior.get("preview"):null,display);
        }else display(trace);
        graphMode();
      }else if(graphOn){
        text("graph-heading","Could not verify this proposal replay. Graph hidden.");
      }
      groups=localGroups();
      const chooser=$("layer");
      chooser.options[3].hidden=chooser.options[3].disabled=!groups;
      const desired=pin?"rgb":focus||stage?"groups":preferredLayer||(grouped.includes(arm)?"groups":"rgb");
      chooser.value=Array.from(chooser.options).some(o=>o.value===desired&&!o.disabled)?desired:"rgb";
      $("groups").hidden=!groupView();
      $("groups").style.visibility="";
      if(groupView())groups.restore(stage,focus);
      if(pin&&search.active(pin.hit)){
        pinNode(pin);
        $("space").value=data.arms[arm].connected?"team":info.cloud?"pair":trace?.cloud?"proposal":"pair";
      }
      drawImages();syncURL();await renderCloud();
    }catch(error){if(!signal.aborted){stop();notice(error.message);over("Unable to load recording.");}}
  }
  function advance(){
    const pos=list.indexOf(current);
    if(pos>=list.length-1){stop();return;}
    show(list[pos+1]);
    timer=setTimeout(advance,1450);
  }
  $("play").onclick=()=>{
    if(timer){stop();return;}
    text("play","Pause");
    if(list.at(-1)===current)show(list[0]);
    timer=setTimeout(advance,1450);
  };
  $("scene").onchange=()=>load($("scene").value,arm);
  $("policy").onchange=()=>switchArm($("policy").value);
  $("prev").onclick=()=>{stop();show(list[list.indexOf(current)-1]);};
  $("next").onclick=()=>{stop();show(list[list.indexOf(current)+1]);};
  $("filter").onchange=()=>filter(current);
  $("scrub").oninput=()=>{stop();show(list[+$("scrub").value]);};
  $("layer").onchange=()=>{
    preferredLayer=$("layer").value;
    $("groups").hidden=!groupView();
    if(!groupView()){
      for(const tag of ["query","target"])$(tag).querySelector(".group-total")?.remove();
      if(graph.model){delete graph.model.companions;viewer.graph(graph.model);}
      syncURL();
    }
    drawImages();
  };
  $("graph").onclick=()=>{
    stop(); graphOn=!graphOn; preferProposal=true;
    if(!data||!events().length||searchPin?.solo){
      graphMode();updateOverlays();
      if(data&&events().length)syncURL();
    }else show(current,searchPin);
  };
  $("next-graph").onclick=()=>{
    const d=graph.data;
    if(!d?.eligible.length)return;
    const indices=d.eligible;
    const next=indices.find(n=>n>current)??indices[0];
    if(arm==="G"||arm==="S"||control[arm]){
      $("filter").value="all";filter(next);
    }else setMethod("G",indices[0]);
  };
  $("space").onchange=()=>{
    const pin=currentPin();
    if(pin&&$("space").value!=="team")pin.whole=false;
    if($("space").value!=="team")preferProposal=$("space").value==="proposal";
    renderCloud();
  };
  $("top").onclick=()=>viewer.top();
  $("fit").onclick=()=>{if($("space").value!=="team"&&(pair?.cloud||graph.data?.cloud))viewer.facePair();else viewer.fit();};
  $("color").onclick=()=>{
    color=color==="rgb"?"rover":"rgb";viewer.color(color);text("color",color==="rgb"?"By agent":"RGB");
  };
  viewer.color("rgb");color="rgb";
  canvases.forEach((canvas,side)=>{
    canvas.onpointermove=canvas.onpointerdown=e=>{
      const r=canvas.getBoundingClientRect();
      const cursor={side,x:(e.clientX-r.left)/r.width,y:(e.clientY-r.top)/r.height};
      if(groupView()){
        const k=groups.hit(cursor,canvas.width,canvas.height);
        if(e.type==="pointerdown")groups.select(k);
        if(e.pointerType!=="touch")groups.hover(k);
        return;
      }
      if(graph.data&&!search.selected()){
        const k=graph.hit(cursor,canvas.width,canvas.height);
        if(e.type==="pointerdown")graph.select(k);
        if(e.pointerType!=="touch")graph.hover(k);
        if($("layer").value==="rgb")return;
      }
      drawImages(cursor);
    };
    canvas.onpointerleave=()=>{if(groupView())groups.hover(null);else{graph.hover(null);drawImages();}};
  });
  request("list").then(names=>{
    for(const [id,title] of Object.entries(names))$("scene").append(new Option(title,id));
    if(Object.hasOwn(names,options.get("scene")))$("scene").value=options.get("scene");
    return load($("scene").value,options.get("arm"),Number(options.get("check"))-1);
  }).catch(err=>notice(err.message));
}
if(typeof module!=="undefined")module.exports={entries,slots,example,used,available,capped,control,chosenArm,showFunnel,searchHighlight,graphHit,entityView,entityHighlight,seedIdentity};
else init();
