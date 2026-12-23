"use strict";

// The server supplies camera-space witnesses. Changing the map only moves
// them; previewing another assignment never changes the recorded ranking.
const InspectionGraph = (()=>{
  const colors=["#54edd4","#ffb65c","#c69fff","#78c1ff","#ff899f","#c1df5c","#ff9ff1","#ffe47d",
                "#60ddff","#ff9768","#7cf893","#989dff"];
  const hue=i=>colors[i%colors.length];
  const short=id=>id.split(":").at(-1);
  const owner=id=>(id.replace(/^entity:/,"").startsWith("group:")?"G":"E")+short(id);
  const local=s=>(s.owner?.startsWith("entity:")?owner(s.owner)+" · ":"")+"part "+short(s.part);
  const key=(i,k)=>i+":"+k;
  const number=k=>k==null||k.startsWith("local:")?null:Number(k.split(":")[0]);
  const identity=k=>number(k)??k;
  const neutral="#f4f6fd";
  const localText=s=>(s.side?"Peer":"Query")+" only · "+(String(s.owner).startsWith("mask:")?
    "Auxiliary mask "+short(s.id)+" · Cannot vote.":
    (s.owner?owner(s.owner)+" · ":"")+"part "+short(s.id)+" · "+
    (s.side&&s.outside?"Outside peer packet size limits.":"No direct match in this check."));
  const move=(T,p)=>T.slice(0,3).map(r=>r[0]*p[0]+r[1]*p[1]+r[2]*p[2]+r[3]);
  const frame=id=>id.replace(/^rover_([a-z])_0*(\d+)$/,(_,a,n)=>a.toUpperCase()+" · "+n);
  const $=id=>document.getElementById(id);
  const why={
    first_choice:"Image similarity chose the first view. Layout was not used.",
    context_missing:"The second view lacked cached context. No layout vote.",
    too_few_cached:"Fewer than two cached alternatives. No layout vote.",
    competing_priors:"Earlier fits disagreed on placement. No layout vote.",
    no_prior:"No prior placement for these agents. No layout vote.",
    other_method:"This method does not use object layout to choose views."
  };

  const rules={N:"Greedy",HG:"Hungarian",GC:"Graph-consistent"};
  const codes=Object.keys(rules);
  // Match by complete local IDs, not array positions, owners or short labels.
  // Include queries omitted by a rule as well as direct partner swaps.
  function changes(assignments){
    const peers=new Map();
    for(const code of codes){
      for(const {sides:[a,b]} of assignments[code].pairs){
        if(!peers.has(a.part))peers.set(a.part,{});
        peers.get(a.part)[code]=b.part;
      }
    }
    return [...peers].filter(([,row])=>new Set(codes.map(k=>row[k])).size>1);
  }
  function preview(trace,actual,rule){
    // Take the comparison baseline from the same report as the pairs.
    // Greedy compares with E32; both competitors compare with Greedy here.
    const {pairs,edges,score,prior_pairs}=trace.assignments[rule];
    return {...trace,pairs,edges,score,prior_pairs,actual,rule};
  }

  function comparison(trace,actual,requested,show){
    const table=$("assignment-table"), rows=changes(trace.assignments);
    const make=(tag,parent,label)=>{
      const el=document.createElement(tag);el.textContent=label;parent.append(el);return el;
    };
    const row=(heading)=>{
      const tr=make("tr",table,"");
      make("th",tr,heading).scope="row";
      return tr;
    };
    const headings=row("Query → peer"), scores=row("Layout");
    const summary=rows.length?rows.length+" changed query "+(rows.length===1?"part":"parts"):
      trace.assignments.N.pairs.length?"All pairs agree":"No part pairs";
    $("assignment-note").textContent=summary+" · Select a column to preview";
    const buttons={};
    function select(code,query){
      for(const key of codes)buttons[key].setAttribute("aria-pressed",String(key===code));
      show(preview(trace,actual,code),query);
    }
    for(const code of codes){
      const th=make("th",headings,"");th.scope="col";
      const b=buttons[code]=make("button",th,code==="GC"?"Graph":rules[code]);
      b.title="Show "+rules[code]+" on these cameras and pose";
      b.onclick=()=>select(code);
      make("td",scores,trace.assignments[code].score.toFixed(4));
    }
    for(const [query,peers] of rows){
      const tr=row("P"+short(query));tr.title=query;
      for(const code of codes){
        const peer=peers[code], cell=make("td",tr,peer==null?"—":"");
        if(peer==null)continue;
        const b=make("button",cell,"P"+short(peer));
        b.title=rules[code]+": "+query+" ↔ "+peer;
        b.setAttribute("aria-label",b.title);
        b.onclick=()=>select(code,query);
      }
    }
    $("assignments").hidden=false;
    select(codes.includes(requested)?requested:actual);
  }

  // In E33 legacy identifies the compact pass, NOT the earlier assignments.
  // Compare full ordered part IDs, never their short labels or parent IDs.
  function discovery(data,baseline){
    const prior=data.prior_pairs;
    const removed=new Map((prior??[]).map(ids=>[JSON.stringify(ids),ids]));
    const pairs=data.pairs.map(p=>{
      const kept=removed.delete(JSON.stringify(p.sides.map(s=>s.part)));
      return {...p,compact:p.legacy,added:prior!=null&&!kept};
    });
    return {...data,baseline,pairs,removed:prior==null?null:[...removed.values()]};
  }
  const plus=p=>p.added??(p.legacy===false);
  // Keep original pair numbers and all scores fixed when filtering.
  const scopes={
    all:{title:"All",show:()=>true},
    extra:{title:"Extra",show:p=>p.legacy===false},
    added:{title:"New",show:p=>p.added===true},
    compact:{title:"Compact",show:p=>p.compact===true},
    expanded:{title:"Expanded",show:p=>p.expanded===true},
    shared:{title:"Shared cap",show:p=>p.shared===true},
    zero:{title:"Zero weight",show:p=>p.vote===0}
  };
  const weight=p=>p.vote??p.affinity;
  const fmt=x=>x>0&&x<.001?"<0.001":x.toFixed(3);
  const weighted=(p,ranked)=>"Affinity "+fmt(p.affinity)+" → "+(ranked?"weight ":"post-fit weight ")+fmt(weight(p));
  function reference(p){
    const r=p.reference;
    if(!r)return "Not audited at this frame pair";
    const geo={support:"geometry supported",disjoint:"disjoint surfaces",unknown:"geometry unresolved"};
    const label={agree:"agrees",disagree:"differs",unknown:"unresolved"};
    const id=r.kind==="none"?"":(r.kind==="instance"?" · instance ":" · semantic label ")+label[r.label];
    return "Offline check: "+geo[r.geometry]+id;
  }
  function describeVote(data,i){
    const p=data.pairs[i];
    const reasons=[];
    if(data.baseline){
      reasons.push(p.compact?"Compact":"Expanded · mutual preference");
      if(p.added)reasons.push("+ New vs. "+data.baseline+" here");
      const missing=p.sides.flatMap((s,k)=>s.owner==null||s.owner.startsWith("part:")?[k?"peer":"query"]:[]);
      if(missing.length)reasons.push("Reduced weight: untracked "+missing.join(" and "));
    }else if(plus(p))reasons.push("+ Extra at this placement");
    if(p.expanded)reasons.push("outside the old size range");
    if(p.shared){
      p.sides.forEach(({owner:id},k)=>{
        if(!id)return;
        const peers=data.pairs.flatMap((other,j)=>i!==j&&other.sides[k].owner===id?["#"+(j+1)]:[]);
        if(peers.length){
          const total=data.pairs.reduce((sum,q)=>sum+(q.sides[k].owner===id?weight(q):0),0);
          reasons.push((k?"peer":"query")+" "+owner(id)+" shares its cap with "+peers.join(", ")+
            (data.baseline?" (combined "+fmt(total)+")":""));
        }
      });
    }
    return [weighted(p,data.ranked),...reasons,...(data.ranked?[reference(p)]:[])].join(" · ");
  }
  function geometry(data, space, scope="all"){
    const matrices=data.transforms[space];
    if(!matrices)return null;
    const nodes=[], edges=[];
    const {show}=scopes[scope];
    data.pairs.forEach((p,i)=>{
      if(!show(p))return;
      p.sides.forEach((s,k)=>nodes.push({key:key(i,k),side:k,label:String(i+1),color:hue(i),
        extra:plus(p),zero:p.vote===0,
        position:move(matrices[k],s.center),points:s.points.map(p=>move(matrices[k],p))}));
      edges.push({a:key(i,0),b:key(i,1),weight:weight(p),kind:"match"});
    });
    const high=Math.max(.00001,...data.edges.map(e=>e.weight));
    for(const s of data.locals||[]){
      const points=s.points.map(p=>move(matrices[s.side],p));
      nodes.push({key:s.key,local:true,side:s.side,color:neutral,position:points[0],points});
    }
    for(const e of data.edges){
      if(!show(data.pairs[e.a])||!show(data.pairs[e.b]))continue;
      for(const k of [0,1])edges.push({a:key(e.a,k),b:key(e.b,k),kind:"spatial",weight:Math.sqrt(e.weight/high)});
    }
    return {nodes,edges};
  }

  function outline(ctx, path, color, size, dashed=false){
    if(path.length<2)return;
    ctx.save();ctx.beginPath();
    for(const [x,y] of path)ctx.lineTo(x,y);
    ctx.closePath();ctx.lineJoin="round";
    ctx.fillStyle=color+"30";ctx.fill();
    ctx.strokeStyle="#09131fcf";ctx.lineWidth=4*size;ctx.stroke();
    if(dashed)ctx.setLineDash([6*size,3*size]);
    ctx.strokeStyle=color;ctx.lineWidth=2.3*size;ctx.stroke();
    ctx.restore();
  }

  function projections(pairs,k,w,h){
    return pairs.map(({sides},i)=>{
      const s=sides[k], samples=s.uv.map(([x,y],j)=>[x*w,y*h,-s.points[j][2]]);
      const path=InspectionCloud.hull(samples.slice());
      const center=samples.reduce(([x,y],p)=>[x+p[0]/samples.length,y+p[1]/samples.length],[0,0]);
      const best=samples.reduce((a,b)=>Math.hypot(a[0]-center[0],a[1]-center[1])<
        Math.hypot(b[0]-center[0],b[1]-center[1])?a:b);
      return {key:key(i,k),path,samples,x:best[0],y:best[1]};
    });
  }

  function ranking(d){
    const box=$("ranking");
    box.replaceChildren();
    if(!d.ranked){
      $("graph-reason").textContent=why[d.reason]+(d.pairs.length?
        " These correspondences use the later RGB-D fit.":"");
      return;
    }
    const winner=d.scores[0], changed=winner.id!==d.control;
    $("graph-reason").textContent=(changed?"Layout changed the choice from "+frame(d.control)+" to "+frame(winner.id):
      "The same view won without the object term")+" · "+d.scores.length+" cached views.";
    // Keep the strongest competitor *without* object support visible even if
    // it dropped below second place once layout was added.
    const other=changed?d.scores.find(r=>r.id===d.control):d.scores[1];
    for(const value of ["Peer frame","Base","+ Layout","Total"]){
      const label=document.createElement("span");label.textContent=value;box.append(label);
    }
    for(const row of [winner,other]){
      for(const value of [frame(row.id),row.base.toFixed(4),"+"+(row.total-row.base).toFixed(4),row.total.toFixed(4)]){
        const cell=document.createElement("b");cell.textContent=value;cell.title=row.id;box.append(cell);
      }
    }
  }

  function comparePairs(data){
    const box=$("pair-change");
    if(data.removed==null)return;
    box.hidden=false;
    const added=data.pairs.filter(plus).length;
    box.textContent="Same cameras & pose vs. "+data.baseline+" · "+
      (data.pairs.length-added)+" kept · "+added+" new · "+data.removed.length+" removed";
    if(data.removed.length){
      const lost=document.createElement("span");
      lost.textContent="Removed: "+data.removed.map(ids=>ids.map(id=>"P"+short(id)).join(" ↔ ")).join(" · ");
      lost.title=data.removed.map(ids=>ids.join(" ↔ ")).join("\n");
      box.append(lost);
    }
  }

  class Overlay {
    constructor(viewer,redraw) {
      this.viewer=viewer;
      this.redraw=redraw;
    }
    clear(){
      this.data=this.model=this.selected=this.hovered=this.space=null;
      this.scope="all";
      this.viewer.graph(null);
      $("graph-heading").textContent="Replaying proposal…";
      $("next-graph").disabled=true;
      $("pair-change").hidden=$("pair-scope").hidden=$("vote-info").hidden=true;
      for(const id of ["pair-list","pair-change","pair-scope","vote-info","graph-count","pair-info","relations","ranking","graph-reason"])$(id).replaceChildren();
    }
    load(data,images,parts,partMatches,grouped=false,baseline=null){
      if(baseline)data=discovery(data,baseline);
      this.data=data;
      this.grouped=grouped;
      this.partMatches=partMatches;
      data.locals=parts.flatMap((rows,k)=>{
        const paired=new Set(data.pairs.map(p=>p.sides[k].part));
        return rows.filter(s=>!paired.has(s.id)&&s.points?.length).map((s,i)=>({
          ...s,key:"local:"+k+":"+i,side:k
        }));
      });
      this.projections=images.map(({width,height},k)=>projections(data.pairs,k,width,height));
      this.locals=images.map(({width,height},k)=>data.locals.filter(s=>s.side===k).map(s=>{
        const samples=s.uv.map(([x,y],j)=>[x*width,y*height,-s.points[j][2]]);
        return {key:s.key,samples,path:InspectionCloud.hull(samples)};
      }));
      $("graph-heading").textContent=data.ranked?"Proposal graph · Before fit":
        data.transforms.pair?"Post-fit only · Not used for selection":"No layout evidence";
      if(data.rule){
        $("graph-heading").textContent+=" · "+rules[data.rule]+(data.rule===data.actual?"":" preview only");
      }
      const compact=data.pairs.filter(p=>p.legacy).length;
      const prefix=baseline?compact+" compact + "+(data.pairs.length-compact)+" expanded · ":
        grouped?"Compact "+compact+" → ":"Same pose · E30 "+compact+" → E31 ";
      $("graph-count").textContent=(partMatches&&data.pairs.length?prefix:"")+
        data.pairs.length+" part pairs · "+data.edges.length+" spatial comparisons";
      $("next-graph").disabled=!data.eligible.length;
      if(baseline)comparePairs(data);
      if(partMatches&&data.pairs.length){
        const filters=$("pair-scope");
        filters.hidden=false;
        const kinds=baseline?["added","compact","expanded"]:["extra"];
        for(const id of ["all",...kinds,"shared","zero"]){
          if(id==="added"&&data.removed==null)continue;
          const {title,show}=scopes[id];
          const count=data.pairs.filter(show).length;
          if(!count&&id==="zero")continue;
          const b=document.createElement("button");
          b.value=id;b.textContent=title+" "+count;
          b.disabled=!count;
          b.setAttribute("aria-pressed",String(id==="all"));
          b.onclick=()=>this.filter(id);
          filters.append(b);
        }
        if(!baseline||data.removed!=null){
          const hint=document.createElement("span");
          hint.textContent=baseline?"+ New at this pose":grouped?"+ Extra vs. one per grouped owner":"+ Extra vs. E30 at the same placement";
          filters.append(hint);
        }
      }
      const list=$("pair-list");
      for(const [i,pair] of data.pairs.entries()){
        const b=document.createElement("button");
        b.textContent=String(i+1)+(plus(pair)?"+":"");
        b.title=pair.sides.map(local).join(" ↔ ")+(partMatches?" · "+describeVote(data,i):"");
        b.setAttribute("aria-label","Pair "+(i+1)+": "+b.title);
        b.style.setProperty("--pair",hue(i));
        if(partMatches){
          b.classList.add("weighted");
          b.classList.toggle("zero",pair.vote===0);
          b.style.setProperty("--weight",100*weight(pair)+"%");
        }
        b.onclick=()=>this.select(key(i,0));
        b.onpointerenter=()=>this.hover(key(i,0));
        b.onpointerleave=()=>this.hover(null);
        list.append(b);
      }
      ranking(data);
      this.details();
    }
    filter(id){
      this.scope=id;
      this.hovered=this.selected=null;
      for(const b of $("pair-scope").querySelectorAll("button"))b.setAttribute("aria-pressed",String(id===b.value));
      Array.from($("pair-list").children).forEach((b,i)=>{b.hidden=!scopes[id].show(this.data.pairs[i]);});
      if(this.space)this.place(this.space);
      this.details();
      this.redraw();
    }
    place(space){
      this.space=space;
      const m=this.model=this.data?geometry(this.data,space,this.scope):null;
      if(m)Object.assign(m,{onSelect:k=>this.select(k),onHover:k=>this.hover(k),
        selected:this.selected,hovered:this.hovered});
      this.viewer.graph(m);
    }
    select(k){
      this.selected=identity(k)===identity(this.selected)?null:k;
      this.sync();
      this.onSelection?.(this.selected);
    }
    hover(k){
      if(this.hovered===k)return;
      this.hovered=k;
      this.sync();
    }
    sync(){
      if(this.model){
        Object.assign(this.model,{selected:this.selected,hovered:this.hovered});
        this.viewer.graph(this.model);
      }
      this.details();
      this.redraw();
    }
    caption(){
      const active=this.hovered??this.selected;
      const localPart=this.data.locals.find(s=>s.key===active);
      if(localPart)return localText(localPart);
      const pairs=this.data.pairs;
      if(!pairs.length)return "Hover to outline a local part. No paired parts in this view.";
      if(!this.partMatches)return "● Query   ◆ Peer   ·   Hover to outline candidate pairs. White = unpaired. Click to pin.";
      const i=number(active), selected=pairs[i];
      if(selected)return "#"+(i+1)+(plus(selected)?" +":"")+" · "+weighted(selected,this.data.ranked)+
        (this.data.ranked&&selected.reference?" · "+reference(selected):
          (selected.shared?" · Shared cap":"")+(selected.expanded?" · Expanded size":""));
      const {show,title}=scopes[this.scope];
      const marker=this.data.baseline?(this.data.removed==null?"":" · + New vs. "+this.data.baseline+" here"):
        this.grouped?" · + Extra vs. one per owner":" · + Extra vs. E30 here";
      return (this.scope==="all"?pairs.length+" part pairs":title+": "+pairs.filter(show).length+" of "+pairs.length)+
        marker+" · White = unpaired. Click to pin.";
    }
    details(){
      if(!this.data)return;
      const i=number(this.hovered??this.selected), {pairs,edges}=this.data;
      Array.from($("pair-list").children).forEach((b,j)=>{
        b.setAttribute("aria-pressed",String(number(this.selected)===j));
        b.classList.toggle("focused",j===i);
      });
      const p=pairs[i];
      const single=this.data.locals.find(s=>s.key===(this.hovered??this.selected));
      const relations=$("relations");
      relations.replaceChildren();
      const detail=$("vote-info");
      detail.hidden=!this.partMatches||!pairs.length;
      if(!detail.hidden)detail.textContent=p?describeVote(this.data,i):
        !this.data.ranked?"Post-fit weights only. No part voted on this choice.":
        this.data.baseline?"Parts match one-to-one. Parents cap their combined vote. Bars show each part’s final weight.":
        "Bars show voting weight. Parts of one local entity share a cap.";
      if(single){
        $("pair-info").textContent=localText(single);
        return;
      }
      $("pair-info").textContent=p?
        "#"+(i+1)+"   ● "+local(p.sides[0])+"   ↔   ◆ "+local(p.sides[1])+
        "   ·   Surface "+p.coverage.toFixed(2)+"   ·   Colour "+p.appearance.toFixed(2)+
        (this.partMatches?"":"   ·   Affinity "+p.affinity.toFixed(2)):
        pairs.length?"Hover a surface or number to trace its outline. Click to pin.":"No paired parts contributed.";
      const {show}=scopes[this.scope];
      const around=edges.filter(e=>(i==null||e.a===i||e.b===i)&&show(pairs[e.a])&&show(pairs[e.b]));
      if(!around.length)return;
      const h=document.createElement("span");h.textContent="Centre distances · query / peer";
      relations.append(h);
      for(const e of around){
        const row=document.createElement("span");
        const delta=Math.abs(e.da-e.db)*100;
        row.textContent=(e.a+1)+"–"+(e.b+1)+"   "+e.da.toFixed(2)+" / "+e.db.toFixed(2)+" m   Δ "+delta.toFixed(1)+" cm";
        row.title="Distance agreement: "+e.agreement.toFixed(3);
        relations.append(row);
      }
    }
    hit({side,x,y},w,h){
      const nodes=this.projections[side].filter((_,i)=>scopes[this.scope].show(this.data.pairs[i]));
      const badge=nodes.find(n=>Math.hypot(n.x-x*w,n.y-y*h)<w*.034);
      return badge?.key??InspectionCloud.pickSurface(nodes.concat(this.locals[side]),x*w,y*h);
    }
    paint(ctx,k,w,groupPreview=false){
      const index=number(this.hovered??this.selected);
      const active=index!=null&&scopes[this.scope].show(this.data.pairs[index])?index:null;
      const points=this.projections[k], scale=w/440;
      const single=this.locals[k].find(s=>s.key===(this.hovered??this.selected));
      if(!groupPreview){
        if(single)outline(ctx,single.path,neutral,scale);
        if(points[active])outline(ctx,points[active].path,hue(active),scale,k===1);
      }
      const badge=(i)=>{
        const {x,y}=points[i], s=scale*(i===active?13:10.5);
        ctx.save();ctx.translate(x,y);
        if(i===active){
          // Keep the actual evidence visible under a pinned/hovered marker.
          const dx=x>w/2?-2.25*s:2.25*s, dy=y>ctx.canvas.height/2?-1.8*s:1.8*s;
          ctx.beginPath();ctx.moveTo(0,0);ctx.lineTo(dx,dy);
          ctx.strokeStyle="#091321";ctx.lineWidth=3*scale;ctx.stroke();
          ctx.strokeStyle=hue(i);ctx.lineWidth=1.5*scale;ctx.stroke();
          ctx.translate(dx,dy);
        }else if(this.hovered!=null||this.selected!=null)ctx.globalAlpha=.32;
        ctx.beginPath();
        if(k){ctx.moveTo(0,-s*1.24);ctx.lineTo(s*1.24,0);ctx.lineTo(0,s*1.24);ctx.lineTo(-s*1.24,0);ctx.closePath();}
        else ctx.arc(0,0,s,0,Math.PI*2);
        const p=this.data.pairs[i];
        ctx.fillStyle=p.vote===0?"#091321":hue(i);ctx.fill();
        ctx.lineWidth=1.6*scale;ctx.strokeStyle="#091321";ctx.stroke();
        if(p.vote===0){ctx.strokeStyle=hue(i);ctx.setLineDash([2*scale,2*scale]);ctx.stroke();ctx.setLineDash([]);}
        ctx.textAlign="center";ctx.textBaseline="middle";
        ctx.font="bold "+(s*1.12)+"px system-ui";ctx.fillStyle=p.vote===0?hue(i):"#091321";
        ctx.fillText(String(i+1),0,.05*s);
        if(plus(p)){
          ctx.beginPath();ctx.arc(.84*s,-.82*s,.56*s,0,Math.PI*2);ctx.fillStyle="#091321";ctx.fill();
          ctx.fillStyle=hue(i);ctx.fillText("+",.84*s,-.78*s);
        }
        ctx.restore();
      };
      points.forEach((p,i)=>{if(i!==active&&scopes[this.scope].show(this.data.pairs[i]))badge(i);});
      if(active!=null)badge(active);
    }
  }
  return {Overlay,geometry,outline,projections,describeVote,scopes,discovery,rules,changes,preview,comparison};
})();
if(typeof module!=="undefined")module.exports=InspectionGraph;
