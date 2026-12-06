"use strict";
// Query results are snapshots, deliberately separate from the advancing map/cameras.
function clipCloud(result) {
  const positions=[],colors=[];
  for (const p of (result.points || []).slice(0,12000)) {
    if (!Array.isArray(p) || p.length!==4 || !p.every(Number.isFinite)) continue;
    const t=Math.max(0,Math.min(1,p[3]/0.4));
    const stops=[[51,71,123],[68,169,165],[255,214,84]];
    const a=t<=.5?0:1, w=2*t-a;
    positions.push(...p.slice(0,3));colors.push(...stops[a].map((v,i)=>Math.round(v+(stops[a+1][i]-v)*w)));
  }
  return {positions,colors,previewPoints:0};
}

function queryScope(state, owners=false) {
  return JSON.stringify([state.map_generation, state.mode,
    state.robots.map(r=>[r.robot_id??r.id,r.session_id,...(owners?[r.shared_entity_revision??null]:[])]).sort((a,b)=>String(a[0]).localeCompare(String(b[0])))]);
}

function installClipSearch($,getState,isOnline,makeViewer) {
  const form=$("query-form"),phrase=$("query-text"),source=$("query-source"),mode=$("query-mode"),
    go=$("query-go"),clearButton=$("query-clear"),status=$("query-status"),result=$("query-result"),
    image=$("query-image"),canvas=$("query-world"),ranking=$("query-ranking"),caption=$("query-caption");
  let serial=0,controller=null,scope=null,ownership=null,sourceKey=null,viewer=null,published=null,imageUrl=null;
  const usable=()=>isOnline() && Boolean(getState()._dashboard?.command_token);
  function clear(message) {
    serial++;controller?.abort();controller=null;published=null;clearButton.hidden=true;
    image.removeAttribute("src");if(imageUrl)URL.revokeObjectURL(imageUrl);imageUrl=null;
    image.hidden=true;canvas.hidden=true;ranking.replaceChildren();result.hidden=true;
    viewer?.update({positions:[],colors:[],previewPoints:0});
    status.textContent=message||"Enter a description and search a recorded observation. Searching does not change identities.";
    go.disabled=!usable() || !phrase.value.trim();
  }
  function refresh() {
    const state=getState(), next=queryScope(state);
    if (scope!==null && next!==scope)clear("Map or rover session changed. Search again for current evidence.");
    scope=next;
    const nextOwners=queryScope(state,true);
    if (ownership!==null && ownership!==nextOwners && mode.value==="entities" && (published||controller))
      clear("Entity links changed. Search again for the current IDs.");
    ownership=nextOwners;
    const ids=state.robots.map(r=>String(r.robot_id??r.id)).sort(), key=JSON.stringify(ids);
    if (sourceKey!==key) {
      const previous=source.value;
      source.replaceChildren(new Option("Shared map · confirmed geometry","map"),...ids.map(id=>new Option(id+" · camera",id)));
      source.value=ids.includes(previous)?previous:"map";sourceKey=key;
    }
    if (!usable() && (published||controller))clear("Coordinator disconnected. Search again after reconnecting.");
    if (published && state.revision!==published.revision)
      status.textContent="Showing a saved search result. The map has since updated; search again to refresh.";
    go.disabled=!usable() || Boolean(controller) || !phrase.value.trim();
  }
  function showRows(data) {
    ranking.replaceChildren();
    const rows=data.entities || [];
    if (!rows.length) return;
    const table=document.createElement("table"), head=table.createTHead().insertRow();
    for(const title of ["Rank","Entity","CLIP similarity","Measured support"]) {
      const th=document.createElement("th"); th.textContent=title; head.append(th);
    }
    const body=table.createTBody();
    for(const row of rows.slice(0,32)) {
      const tr=body.insertRow(), name=row.shared_id?"Shared "+row.shared_id:
        "Local "+(row.members?.[0]?.robot_id || data.robot)+" · "+row.local_id;
      const support=row.captures!=null?row.captures+" captures":row.pixels+" pixels";
      for(const val of [row.rank,name,Number.isFinite(row.score)?row.score.toFixed(3):"—",support])
        tr.insertCell().textContent=val;
    }
    ranking.append(table);
  }
  form.addEventListener("submit",async event=>{
    event.preventDefault();if (!usable()||!phrase.value.trim())return;
    clear();const id=serial, snapshot=getState(),payload={text:phrase.value.trim(),robot:source.value,mode:mode.value},bound=queryScope(snapshot,payload.mode==="entities");
    controller=new AbortController();const flight=controller,timer=setTimeout(()=>flight.abort(),90000);
    clearButton.hidden=false;go.disabled=true;status.textContent="Scoring measured evidence with CLIP…";
    try {
      const reply=await fetch("/api/query",{method:"POST",cache:"no-store",headers:{"Content-Type":"application/json","X-CrossMaps-Token":snapshot._dashboard.command_token},body:JSON.stringify(payload),signal:flight.signal});
      const data=await reply.json();
      if (id!==serial || bound!==queryScope(getState(),payload.mode==="entities"))return;
      if (!reply.ok || data.ok!==true)throw new Error(data.error || "Query unavailable.");
      if (data.robot!==payload.robot||data.mode!==payload.mode||data.generation!==getState().map_generation)
        throw new Error("The map or query changed. Search again.");
      if(data.robot!=="map" && !getState().robots.some(r=>(r.robot_id??r.id)===data.robot && r.session_id===data.session_id))
        throw new Error("The camera session changed. Search again.");
      published=data;result.hidden=false;
      const scoreRange=[data.score_min,data.score_max].every(Number.isFinite)?
        " Score range "+data.score_min.toFixed(3)+" to "+data.score_max.toFixed(3)+".":"";
      let message;
      if(data.robot==="map") {
        canvas.hidden=false;
        viewer??=makeViewer(canvas);const cloud=clipCloud(data);
        viewer.autoFit=true;viewer.update(cloud);if(viewer.gl)viewer.draw();
        if(!viewer.gl || !cloud.positions.length) canvas.hidden=true;
        message=(viewer.gl?"":"3-D rendering is unavailable in this browser. ")+
          cloud.positions.length/3+" measured points from "+data.capture_count+" captures. "+
          (data.mode==="entities"?"Only ranked object or surface owners shown. ":"Includes measured segments without an entity. ")+
          "Blue → teal → yellow: increasing similarity (0 to 0.4).";
      } else {
        if(typeof data.jpeg_base64!=="string"||!data.jpeg_base64.length||data.jpeg_base64.length>8*1024*1024)throw new Error("No usable image was returned.");
        const bytes=Uint8Array.from(atob(data.jpeg_base64),c=>c.charCodeAt(0));
        imageUrl=URL.createObjectURL(new Blob([bytes],{type:"image/jpeg"}));image.src=imageUrl;image.hidden=false;
        message="Capture "+data.capture_id+(Number.isFinite(data.age_s)?" · "+data.age_s.toFixed(1)+" s old at query":"")+". "+
          (data.mode==="heatmap"?"Coarse image-patch heatmap, not a segmentation mask. ":
          (data.ownership_basis==="capture_owners_v1"?"Recorded ownership masks. ":"Sparse recorded ownership. ")+"Unassigned pixels are not ranked. ");
      }
      caption.textContent=(data.recorded?"Recording":"Snapshot")+" · "+data.model+". "+message+scoreRange+
        " Scores are CLIP cosine similarity, not probabilities; no confidence weighting.";
      showRows(data);
      status.textContent="Results for “"+payload.text+"” · "+(data.robot==="map"?"shared map":data.robot)+".";
    } catch(err) {
      if(id===serial)clear(err.name==="AbortError"?"Search timed out. Try again.":err.message);
    } finally {clearTimeout(timer);if(id===serial){controller=null;go.disabled=!usable()||!phrase.value.trim();}}
  });
  phrase.addEventListener("input",()=>clear());for(const el of [source,mode])el.addEventListener("change",()=>clear());
  clearButton.addEventListener("click",()=>clear());
  return {refresh,clear};
}
if(typeof module!=="undefined" && module.exports)module.exports={clipCloud,queryScope,installClipSearch};
