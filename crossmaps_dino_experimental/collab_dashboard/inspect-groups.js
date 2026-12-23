"use strict";

// Preview the same captured observations at four stages.
// The method selector alone changes the scored replay. No inferred peer
// correspondence is added to the proposal graph by a local parent.
const InspectionGroups=(()=>{
  const stageOf={J:"J",K:"J",D:"D",T:"D",F:"F",L:"F",O:"O",H:"O",I:"J",Y:"J",N:"O",B:"O",
                 HG:"O",HD:"O",GC:"O",GD:"O"};
  const labels={J:"Original",D:"Deduplicate",F:"Planes",O:"Objects"};
  const levels=Object.keys(labels);
  const kinds={duplicate:1,plane:2,object:3};
  const palette=["#5bdfef","#ffb65c","#c69fff","#99df7e","#ff8c9a","#c1df5c","#ff9ff1","#ffe47d",
                 "#60adff","#ff975e","#64e7b6","#989dff"];
  const $=id=>document.getElementById(id);
  const short=id=>String(id).split(":").at(-1);
  const tag=r=>(r.aux?"M":"P")+short(r.id);
  const ownerName=(v,row)=>v==null||String(v).startsWith("mask:")?tag(row):
    (String(v).startsWith("group:")?"G":"E")+short(v);
  function reason(link,byId){
    const detail=[{duplicate:"Duplicate",plane:"Plane",object:"Object"}[link.kind]+" "+
      tag(byId.get(link.a))+" + "+tag(byId.get(link.b))];
    if(Number.isFinite(link.dino))detail.push("DINO "+link.dino.toFixed(2));
    if(Number.isFinite(link.angle_deg))detail.push(link.angle_deg.toFixed(1)+"°");
    if(Number.isFinite(link.offset_m))detail.push(Math.round(1000*link.offset_m)+" mm offset");
    if(Number.isFinite(link.overlap))detail.push(Math.round(100*link.overlap)+"% overlap");
    if(Number.isFinite(link.gap_m)&&link.kind==="object")detail.push((100*link.gap_m).toFixed(1)+" cm gap");
    return detail.join(" · ");
  }

  function verdict(link){
    const r=link.reference;
    if(!r)return "";
    const instance=r.source==="instance", noun=instance?"instance":"class";
    if(r.label==="unknown")return "Unresolved "+noun;
    const label=v=>String(v).split("/").at(-1).replaceAll("_"," ");
    if(r.label==="disagree")return (instance?"Instance conflict: ":"Class conflict: ")+label(r.left)+" ≠ "+label(r.right);
    return (instance?"Same instance: ":"Same class: ")+label(r.left);
  }

  function indexTree(parts,tree,side){
    const aux=new Set(tree.aux);
    const rows=parts.map((p,i)=>({...p,side,aux:aux.has(p.id),key:"local:"+side+":"+i,stages:{}}));
    const byId=new Map(rows.map(r=>[r.id,r]));
    const owners=tree.owners, counts={};
    for(const stage of levels){
      const groups=new Map();
      for(const row of rows){
        const owner=owners[stage][row.id];
        // An absent owner is *not* an equivalence class.
        const key=owner==null?row:owner;
        if(!groups.has(key))groups.set(key,{name:ownerName(owner,row),members:[],links:[]});
        const group=groups.get(key);
        group.members.push(row);
        row.stages[stage]=group;
      }
      counts[stage]=groups.size;
    }
    for(const link of tree.links){
      const a=byId.get(link.a), b=byId.get(link.b);
      if(!a||!b)continue; // count and outline only visible samples
      for(const stage of levels.slice(kinds[link.kind])){
        if(a.stages[stage]===b.stages[stage])a.stages[stage].links.push(link);
      }
    }
    const unique=(members,stage)=>Array.from(new Set(members.map(r=>r.stages[stage])));
    const families=unique(rows,"O");
    families.sort((a,b)=>b.links.length-a.links.length);
    families.forEach((family,i)=>{
      family.changed=unique(family.members,"J").length>1;
      family.color=palette[(i*5+side*2)%palette.length];
      for(const stage of levels){
        const parts=unique(family.members,stage);
        parts.forEach(group=>{
          // Keep the representative colour stable when combining pieces.
          const seed=family.members.indexOf(group.members[0]);
          group.color=palette[(i*5+seed+side*2)%palette.length];
        });
      }
    });
    return {rows,byId,counts,changed:families.filter(f=>f.changed),unique};
  }

  // Map selected part IDs back to graph keys. Pair indices stay local to
  // the displayed assignment and never change when previewing another stage.
  function associate(views,graph){
    for(const row of graph?.locals||[]){
      const member=views[row.side].byId.get(row.id);
      if(member)member.key=row.key;
    }
    for(const [index,pair] of (graph?.pairs||[]).entries()){
      pair.sides.forEach(({part},side)=>{
        const member=views[side].byId.get(part);
        if(member)Object.assign(member,{key:index+":"+side,pair:index});
      });
    }
  }

  function trace(views,key){
    const active=views.flatMap(v=>v.rows).find(r=>r.key===key);
    const selected=[null,null];
    if(!active)return selected;
    selected[active.side]=active.stages.O;
    // Follow exact part pairs only, never matching by the local owner ID.
    // If these point to multiple different parents, do not pick a winner.
    const peer=views[1-active.side];
    const matches=active.stages.O.members.flatMap(row=>row.pair==null?[]:
      peer.rows.filter(other=>other.pair===row.pair));
    const partners=peer.unique(matches,"O");
    if(partners.length===1)selected[1-active.side]=partners[0];
    else if(active.pair!=null)selected[1-active.side]=matches.find(m=>m.pair===active.pair)?.stages.O;
    return selected;
  }

  function fromLink(views,value){
    const match=/^([01]):(.+)$/.exec(value);
    if(!match)return null;
    const view=views[+match[1]], id=match[2];
    if(view.byId.has(id))return view.byId.get(id);
    const candidates=view.rows.filter(row=>tag(row)===(/^\d+$/.test(id)?"P"+id:id));
    return candidates.length===1?candidates[0]:null;
  }

  class Preview{
    constructor(pair,images,arm,graph,redraw){
      this.graph=graph;
      this.redraw=redraw;
      this.method=stageOf[arm];
      this.views=pair.parts.map((rows,i)=>indexTree(rows,pair.trees[i],i));
      associate(this.views,graph.data);
      this.views.forEach((v,i)=>{
        const {width:w,height:h}=images[i];
        for(const row of v.rows){
          row.samples=row.uv.map(([x,y],j)=>[x*w,y*h,-row.points[j][2]]);
          row.path=InspectionCloud.hull(row.samples);
        }
        const side=i?"peer":"query", chips=$(side+"-groups");
        chips.replaceChildren();
        for(const family of v.changed){
          const button=family.button=document.createElement("button");
          const key=(family.members.find(r=>r.pair!=null)??family.members.find(r=>!r.aux)??family.members[0]).key;
          button.textContent=family.name+" ×"+family.members.length;
          button.title="Final group "+family.name+" · "+family.members.map(tag).join(", ");
          button.style.setProperty("--swatch",family.color);
          button.onpointerenter=()=>this.hover(key);
          button.onpointerleave=()=>this.hover(null);
          button.onclick=()=>this.select(key);
          chips.append(button);
        }
        if(!v.changed.length)chips.textContent="No groups changed";
      });
      for(const b of $("stages").children)b.onclick=()=>{this.stage=b.value;this.redraw();};
      this.stage=this.method;
    }
    restore(stage,focus){
      if(levels.includes(stage))this.stage=stage;
      const row=fromLink(this.views,focus);
      if(row)this.select(row.key);
    }
    pinned(){
      const key=this.graph.data?this.graph.selected:this.selected;
      const row=this.views.flatMap(v=>v.rows).find(r=>r.key===key);
      if(!row)return null;
      const compact=row.side+":"+(row.aux?tag(row):short(row.id));
      return fromLink(this.views,compact)===row?compact:row.side+":"+row.id;
    }
    hit({side,x,y},w,h){
      return this.graph.data?this.graph.hit({side,x,y},w,h):InspectionCloud.pickSurface(this.views[side].rows,x*w,y*h);
    }
    hover(k){
      if(this.graph.data)return this.graph.hover(k);
      if(this.hovered===k)return;
      this.hovered=k;this.redraw();
    }
    select(k){
      if(this.graph.data)return this.graph.select(k);
      this.selected=this.selected===k?null:k;this.redraw();
    }
    describe(v,i,focus,pinned){
      const stage=this.stage;
      const name=i?"peer":"query";
      const label=$(i?"target":"query");
      const counter=label.querySelector(".group-total")||document.createElement("span");
      if(!counter.className){
        counter.className="group-total";
        counter.title="Visible owners, masks and individual unassigned parts. Not a physical object count.";
        label.append(counter);
      }
      counter.textContent=v.counts.J+" → "+v.counts[stage]+" groups";
      for(const family of v.changed){
        family.button.classList.toggle("focused",family===focus);
        family.button.setAttribute("aria-pressed",String(family===pinned));
      }
      const box=$(name+"-links");
      box.classList.toggle("conflict",false);
      if(!focus){
        box.textContent=v.changed.length?"Pin a final group, then switch stages to see how its pieces were joined.":
          "Hover a part to inspect it.";
        box.title="";
        return;
      }
      const grouping=v.unique(focus.members,stage);
      const lines=[grouping.map(g=>{
        const members=g.members.map(r=>tag(r)+(r.pair==null?"":"↔#"+(r.pair+1)));
        return g.name===members[0]?g.name:g.name+" ["+members.join(", ")+"]";
      }).join("  ")];
      const links=grouping.flatMap(g=>g.links).sort((a,b)=>kinds[b.kind]-kinds[a.kind]);
      const conflict=link=>link.reference?.label==="disagree";
      links.sort((a,b)=>Number(conflict(b))-Number(conflict(a)));
      box.classList.toggle("conflict",links.some(conflict));
      for(const link of links){
        const check=verdict(link);
        lines.push((check?"Offline · "+check+" · ":"")+reason(link,v.byId));
      }
      if(!links.length)lines.push("No new links in this group at this stage.");
      const detail=lines.join("\n");
      if(detail!==box.textContent){
        box.title=box.textContent=detail;
        box.scrollTop=0;
      }
    }
    update(){
      const g=this.graph, stage=this.stage;
      const {selected,hovered}=g.data?g:this;
      const pin=trace(this.views,selected);
      this.focus=hovered==null?pin:trace(this.views,hovered);
      $("group-method").textContent=(stage===this.method?"":"Preview only · ")+"Method: "+labels[this.method];
      for(const b of $("stages").children)b.setAttribute("aria-pressed",String(b.value===stage));
      this.views.forEach((v,i)=>this.describe(v,i,this.focus[i],pin[i]));
      this.place();
    }
    place(){
      const g=this.graph;
      if(g.model&&this.focus){
        g.model.companions=new Map(this.focus.flatMap(f=>f?f.members.map(r=>[r.key,r.stages[this.stage].color]):[]));
        g.viewer.graph(g.model);
      }
    }
    paint(ctx,i,w){
      const focus=this.focus[i], stage=this.stage, scale=w/440;
      ctx.save();
      for(const row of this.views[i].rows){
        const group=row.stages[stage], family=row.stages.O;
        if(focus?family!==focus:!family.changed)continue;
        if(focus)InspectionGraph.outline(ctx,row.path,group.color,scale*.82,row.aux);
        ctx.fillStyle=group.color;
        const size=scale*(focus?3.5:2.6);
        for(const [x,y] of row.samples)ctx.fillRect(x-size/2,y-size/2,size,size);
      }
      ctx.restore();
    }
  }
  return {stageOf,indexTree,associate,trace,fromLink,reason,verdict,Preview};
})();
if(typeof module!=="undefined")module.exports=InspectionGroups;
