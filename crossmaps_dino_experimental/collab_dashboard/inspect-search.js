"use strict";

// CLIP ranks local observations. Only the recorded graph can supply a peer.
const InspectionSearch=(()=>{
  function bestCheck(events,frame){
    const priority={confirmed:5,later:4,alone:3,deferred:2,rejected:2,failed:1};
    let best=null,high=-1;
    events.forEach((e,index)=>{
      if(e.q!==frame&&e.t!==frame)return;
      const side=e.q===frame?0:1;
      // Among equally useful checks, prefer a second choice (possible
      // layout evidence), then the query side (admits expanded parts).
      const score=4*(priority[e.state]??0)+(e.order===1?2:0)+(side===0?1:0);
      if(score>high){high=score;best={index,side};}
    });
    return best;
  }

  function graphKey(graph,side,part){
    if(!graph)return null;
    const index=graph.pairs.findIndex(p=>p.sides[side].part===part);
    if(index>=0)return index+":"+side;
    return graph.locals?.find(s=>s.side===side&&s.id===part)?.key??null;
  }

  async function query(scene,text,signal){
    const session=await fetch("/api/inspect/session",{cache:"no-store",signal});
    const token=session.ok&&(await session.json())._dashboard?.command_token;
    if(!token)throw Error("Search requires a local dashboard session.");
    signal.throwIfAborted();
    const reply=await fetch("/api/inspect/query",{method:"POST",cache:"no-store",signal,
      headers:{"Content-Type":"application/json","X-CrossMaps-Token":token},
      body:JSON.stringify({scene,text})});
    const result=await reply.json();
    if(!reply.ok||result.error||!Array.isArray(result.results))throw Error(result.error||"Search unavailable.");
    return result;
  }

  function install($,describe,events,open,onClear){
    const form=$("search-form"), input=$("search-text"), go=$("search-go"), clear=$("search-clear");
    const status=$("search-status"), results=$("search-results"), recenter=$("search-recenter");
    const hint="CLIP searches this recording only. Results do not affect alignment.";
    let scene,request,selected=null;
    function select(hit,button,term){
      selected=hit;
      for(const b of results.children)b.setAttribute("aria-pressed",String(b===button));
      $("work").classList.toggle("search-active",!!hit);
      recenter.hidden=!hit;
      if(!hit)return;
      // Scroll just the strip. Changing parts should not move the map.
      if(button.offsetLeft<results.scrollLeft)results.scrollLeft=button.offsetLeft;
      else if(button.offsetLeft+button.offsetWidth>results.scrollLeft+results.clientWidth)
        results.scrollLeft=button.offsetLeft+button.offsetWidth-results.clientWidth;
      open(hit,bestCheck(events(),hit.frame),term);
    }
    function deselect(){
      if(!selected)return;
      select(null);
      onClear?.();
    }
    function controls(){
      go.disabled=!!request||!input.value.trim();
      clear.hidden=!input.value;
      clear.textContent=request?"Cancel":"Clear";
      results.setAttribute("aria-busy",String(!!request));
    }
    function reset(message=hint,error=false){
      request?.abort();request=null;
      deselect();results.hidden=true;results.replaceChildren();
      status.textContent=message;
      status.classList.toggle("error",error);
      controls();
    }
    function selector(hit,term){
      const b=document.createElement("button");
      const time=describe(hit.frame), part=(hit.owner?.startsWith("mask:")?"M":"P")+hit.part.split(":").at(-1);
      const score="Cosine "+hit.score.toFixed(3);
      b.title=hit.part+(hit.owner==null?"":" · Local owner "+hit.owner);
      b.setAttribute("aria-controls","cloud");
      for(const label of [part,time,score]){
        const span=document.createElement("span");span.textContent=label;b.append(span);
      }
      b.onclick=()=>select(hit,b,term);
      return b;
    }
    input.oninput=()=>reset();
    clear.onclick=()=>{input.value="";reset();input.focus();};
    form.onsubmit=async e=>{
      e.preventDefault();
      const text=input.value.trim();
      if(!scene||request||!text)return;
      reset("Searching recorded parts… The first search may take a moment.");
      const flight=request=new AbortController();
      controls();
      const timer=setTimeout(()=>flight.abort(),120000);
      try{
        const data=await query(scene,text,flight.signal);
        if(request!==flight)return;
        flight.signal.throwIfAborted();
        const count=data.results.length;
        results.replaceChildren(...data.results.map(hit=>selector(hit,text)));
        results.hidden=!count;
        results.scrollLeft=0;
        status.textContent=(count?count+(count===1?" result":" results"):"No matching parts")+" · "+data.parts.toLocaleString()+
          " part observations in "+data.frames.toLocaleString()+" frames · "+data.model+" · Cosine, not confidence";
        if(count)select(data.results[0],results.children[0],text);
      }catch(err){
        if(request===flight)reset(flight.signal.aborted?"Search timed out. Try again.":err.message,true);
      }finally{
        clearTimeout(timer);
        if(request===flight){request=null;controls();}
      }
    };
    return {deselect,active:hit=>hit===selected,selected:()=>selected,recording(name){
      scene=name;input.value="";reset();$("search").hidden=!name;
    }};
  }
  // The caller owns the source segment, evidence and cloud. Controls only
  // describe that evidence and report requests to change the display.
  function entityControls($,onScope,onAgent,onId){
    const panel=$("entity-panel"), segment=$("entity-segment"), whole=$("entity-whole");
    const status=$("entity-status"), agents=$("entity-agents"), details=$("entity-details");
    const evidence=$("entity-evidence"), ids=$("entity-ids"), options=$("entity-id-options");
    segment.onclick=()=>onScope(false);
    whole.onclick=()=>onScope(true);
    const count=(n,label)=>n.toLocaleString()+" "+label+(n===1?"":"s");
    function scope(all,message,error=false){
      panel.hidden=false;
      segment.setAttribute("aria-pressed",String(!all));
      whole.setAttribute("aria-pressed",String(all));
      status.textContent=message;
      status.classList.toggle("error",error);
    }
    function reset(){
      agents.hidden=details.hidden=ids.hidden=true;
      details.open=false;
      agents.replaceChildren();evidence.replaceChildren();options.replaceChildren();
    }
    function line(label,text,color){
      const row=document.createElement("p"), title=document.createElement("b");
      title.textContent=label;
      if(color)title.style.setProperty("--agent",color);
      row.append(title,text);
      evidence.append(row);
    }
    function identities(shared,active){
      ids.hidden=!shared;
      const rows=shared?.entities??[];
      if(options.children.length!==rows.length)
        options.replaceChildren(...rows.map(()=>document.createElement("button")));
      if(!shared)return;
      $("entity-id-note").textContent=!rows.length?"No confirmed shared ID in this trace.":
        rows.some(r=>r.seed)?"Confirmed shared IDs:":"No confirmed ID for the selected part. Related IDs:";
      rows.forEach((row,i)=>{
        const b=options.children[i];
        b.textContent=row.id+(row.seed?" · selected track":" · other parts");
        b.setAttribute("aria-controls","cloud");
        b.setAttribute("aria-pressed",String(active===row.id));
        b.onclick=()=>onId(row.id);
      });
    }
    function show({groups,links,connected,method,id,checks,since,revisits},selectedRobot=null,shared){
      const isolated=groups.find(g=>g.robot===selectedRobot);
      const matches=n=>n+(n===1?" match":" matches");
      const confirmed=id!=null;
      const allChecks=confirmed?checks:links.flatMap(l=>l.checks);
      const note=confirmed?id+" members only · Independent support by #"+since+" (final map).":
        links.length?matches(allChecks.length)+" across "+count(links.length,"distinct part pair")+", not a confirmed shared ID.":
        "Local only. No direct matches in this trace.";
      const hint=isolated?" Select "+isolated.label+" again to show all.":
        groups.length>1?" Click an agent to isolate.":"";
      scope(true,"Whole recording · "+method+" · "+note+(connected?"":" No shared map.")+hint);
      if(confirmed)whole.setAttribute("aria-pressed","false");
      identities(shared,id);
      agents.hidden=details.hidden=false;
      $("entity-explainer").hidden=confirmed||!links.length;
      $("entity-id-explainer").hidden=!confirmed;
      $("entity-key").hidden=!groups.some(g=>g.parts.some(p=>p.startsWith("M")));
      // Reuse buttons so toggling an agent does not displace keyboard focus.
      if(agents.children.length!==groups.length)
        agents.replaceChildren(...groups.map(()=>document.createElement("button")));
      evidence.replaceChildren();
      groups.forEach((g,i)=>{
        const b=agents.children[i], selected=g.robot===selectedRobot;
        const parts=g.parts.join(", "), frames=count(g.frames,"frame");
        const endpoint=g.label+" · ";
        const checks=links.filter(l=>l.a.startsWith(endpoint)||l.b.startsWith(endpoint)).flatMap(l=>l.checks);
        const action=selected?"Show all agents":"Isolate agent "+g.label;
        b.textContent=g.label+" · "+count(g.parts.length,"part");
        b.style.setProperty("--agent",g.color);
        b.setAttribute("aria-pressed",String(selected));
        b.setAttribute("aria-controls","cloud");
        b.setAttribute("aria-label",action+" · "+b.textContent+" · "+frames);
        b.title=action+"\n"+frames+" · "+parts+(checks.length?"\nChecks: "+[...new Set(checks)].sort((a,b)=>a-b).map(n=>"#"+n).join(", "):"");
        b.onclick=()=>onAgent(selected?null:g.robot);
        line(g.label+" · "+frames,parts,g.color);
      });
      if(confirmed)line("ID checks",checks.map(n=>"#"+n).join(", "));
      if(confirmed&&revisits)line("Stored views",count(revisits,"additional pair")+" from local track histories");
      for(const link of links)line(matches(link.checks.length),link.a+" ↔ "+link.b+" · "+link.checks.map(n=>"#"+n).join(", "));
      const total=new Set(allChecks).size;
      $("entity-summary").textContent=total?"Part IDs & "+count(total,"supporting check"):"Local part IDs";
    }
    return {
      hide(){reset();panel.hidden=true;},
      segment(){reset();scope(false,"One segment. Whole entity traces related parts across the recording.");},
      loading(){reset();scope(true,"Tracing parts across the recording…");},
      error(){reset();scope(true,"Could not load the entity. Retry Whole entity or choose Segment.",true);},
      show
    };
  }
  return {bestCheck,graphKey,install,entityControls};
})();
if(typeof module!=="undefined")module.exports=InspectionSearch;
