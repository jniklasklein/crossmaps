// One read-only viewer for the portable research overview and the local match inspector.
;(()=>{
const root=document.getElementById("trajectory-maps");
if(!root)return;
const by=id=>root.querySelector("#cm-"+id);
function mount(data,initial){
 root.innerHTML=`<div class="cm-head">
<strong>Optimized paths vs. ground truth</strong>
<div class="text-small text-muted" id="cm-source"></div>
<div class="text-small text-muted">Top view · One rigid fit for the team, without rescaling</div>
</div>
<div class="viz-controls">
<label class="form-label">Benchmark scene<select class="form-select" id="cm-scene"></select></label>
<label class="form-label">Benchmark method<select class="form-select" id="cm-model"></select></label>
</div>
<div class="cm-info tabular-nums" aria-live="polite">
<span>Team 3D RMSE <span class="cm-stat" id="cm-score"></span></span>
<span class="text-small text-muted" id="cm-count"></span>
</div>
<div class="cm-legend">
<span class="cm-key"><i></i>Estimate</span>
<span class="cm-key"><i class="cm-ref"></i>Ground truth</span>
<span>○ Start</span><span>■ End</span>
<span class="text-muted" id="cm-axes"></span>
</div>
<div id="cm-rovers" role="group" aria-label="Path view and individual 3D RMSE" class="viz-row tabular-nums"></div>
<div class="text-small tabular-nums" id="cm-inspect"></div>
<div class="cm-views" id="cm-maps"></div>
<div class="text-small text-muted" id="cm-notes"></div>`;
const scene=by("scene"),model=by("model"),maps=by("maps"),buttons=by("rovers");
const variants=[["E25 · Motion correction in optimizer","E25 · Nominal motion"],["E28 C · Scene graph","E28 A · Whole image","E28 B · Objects only"]];
let s=0,m=0,focus=-1,width=0;
const outdoor=()=>s<2, ink=i=>"var(--viz-series-"+(i+1)+")";
const dist=x=>outdoor()?x.toFixed(2)+" m":(100*x).toFixed(2)+" cm";
const opts=(el,items,index)=>{el.replaceChildren(...items.map((t,i)=>new Option(t,i)));el.selectedIndex=index};
const svg=(p,tag,attrs,txt)=>{
 const e=document.createElementNS("http://www.w3.org/2000/svg",tag);
 for(const [k,v] of Object.entries(attrs))e.setAttribute(k,v);
 if(txt!=null)e.textContent=txt;
 p.append(e);return e;
};
function axes(v,j,sc){
 const [a,b]=[v[2*j]/sc,v[2*j+1]/sc];
 return outdoor()?[a,b]:[b,a];
}
function nice(n){
 const b=10**Math.floor(Math.log10(n));
 return b*[1,2,2.5,5,10].find(f=>f*b>=n-1e-10);
}
function panel(items,small){
 const d=data[s],sc=d.scale;
 const part=document.createElement("div");part.className="cm-map";maps.append(part);
 if(small){
  const i=items[0],t=d.tracks[i],label=document.createElement("div");
  label.className="cm-caption text-small tabular-nums";
  label.style.setProperty("--series",ink(i));
  label.innerHTML='<span><span class="cm-dot"></span>'+t.name+'</span><span>'+dist(t.error[m])+'</span>';
  part.append(label);
 }
 const w=part.clientWidth||320,h=small?Math.round(Math.min(w*.8,250)):Math.round(Math.min(525,Math.max(282,w*.71)));
 const g=svg(part,"svg",{width:w,height:h,viewBox:"0 0 "+w+" "+h,role:"img","aria-label":items.map(i=>d.tracks[i].name+" "+dist(d.tracks[i].error[m])).join(", ")+" vs. ground truth, top view"});
 const L=small?34:42,R=16,T=12,B=26;
 let lo=[Infinity,Infinity],hi=[-Infinity,-Infinity];
 for(const i of items){
  const t=d.tracks[i];
  for(const a of [t.gt,...t.pred])for(let j=0;j<a.length/2;j++){
   const z=axes(a,j,sc);
   for(let p=0;p<2;p++){lo[p]=Math.min(lo[p],z[p]);hi[p]=Math.max(hi[p],z[p])}
  }
 }
 const zoom=.935*Math.min((w-L-R)/(hi[0]-lo[0]),(h-T-B)/(hi[1]-lo[1]));
 const x0=(w+L-R-zoom*(lo[0]+hi[0]))/2,y0=(h+T-B+zoom*(lo[1]+hi[1]))/2;
 const pix=([x,y])=>[x0+x*zoom,y0-y*zoom];
 const step=nice((small?56:72)/zoom);
 const fmt=n=>String(+n.toFixed(3)).replace("-","−");
 const grid=svg(g,"g",{"pointer-events":"none"});
 for(let k=Math.ceil((L-x0)/zoom/step);k<=(w-R-x0)/zoom/step;k++){
  const x=x0+k*step*zoom;
  svg(grid,"line",{x1:x,x2:x,y1:T,y2:h-B,stroke:"var(--border)","stroke-opacity":.66});
  svg(grid,"text",{x,y:h-7,class:"cm-label","text-anchor":"middle"},fmt(k*step));
 }
 for(let k=Math.ceil((y0-h+B)/zoom/step);k<=(y0-T)/zoom/step;k++){
  const y=y0-k*step*zoom;
  svg(grid,"line",{x1:L,x2:w-R,y1:y,y2:y,stroke:"var(--border)","stroke-opacity":.66});
  svg(grid,"text",{x:L-6,y:y+4,class:"cm-label","text-anchor":"end"},fmt(k*step));
 }
 const refs=svg(g,"g",{}),est=svg(g,"g",{}),ends=svg(g,"g",{}),points=[];
 for(const i of items){
  const t=d.tracks[i],col=ink(i),gaps=new Set(t.breaks);
  const list=a=>Array.from({length:a.length/2},(_,j)=>pix(axes(a,j,sc)));
  const pred=list(t.pred[m]),gt=list(t.gt);
  const path=a=>a.map(([x,y],j)=>(j&&!gaps.has(j)?"L":"M")+x.toFixed(2)+","+y.toFixed(2)).join("");
  const common={fill:"none","stroke-linejoin":"round","stroke-linecap":"round"};

  svg(refs,"path",{...common,d:path(gt),stroke:"var(--foreground)","stroke-width":small?1.4:1.8,"stroke-dasharray":small?"3 3":"5 4",opacity:items.length===1 ? .85 : .7});
  svg(est,"path",{...common,d:path(pred),stroke:col,"stroke-width":small?1.85:items.length===1?2.85:2.25,opacity:.93});
  const [a,b]=pred[0],[c,e]=pred[pred.length-1],r=small?3.2:4.2;
  svg(ends,"circle",{cx:a,cy:b,r,fill:"var(--background)",stroke:col,"stroke-width":2});
  svg(ends,"rect",{x:c-r,y:e-r,width:2*r,height:2*r,stroke:"var(--background)",fill:col});
  pred.forEach(([x,y],j)=>points.push({x,y,v:gt[j][0],u:gt[j][1],i}));
 }
 const marker=svg(g,"g",{"pointer-events":"none"});
 function inspect(e){
  const rect=g.getBoundingClientRect(),a=(e.clientX-rect.left)*w/rect.width,b=(e.clientY-rect.top)*h/rect.height;
  let best=24*24,pt=null;
  for(const p of points){const ds=(a-p.x)**2+(b-p.y)**2;if(ds<best){best=ds;pt=p}}
  marker.replaceChildren();
  if(!pt){notice();return}
  const {x,y,v,u,i}=pt;
  svg(marker,"line",{x1:x,y1:y,x2:v,y2:u,stroke:"var(--foreground)","stroke-width":1.6});
  svg(marker,"circle",{cx:v,cy:u,r:5,stroke:"var(--foreground)",fill:"var(--background)","stroke-width":1.7});
  svg(marker,"circle",{cx:x,cy:y,r:3.5,stroke:"var(--background)",fill:ink(i)});
  by("inspect").textContent=d.tracks[i].name+" · Horizontal gap here: "+dist(Math.hypot(x-v,y-u)/zoom);
 }
 g.addEventListener("pointermove",inspect);
 g.addEventListener("click",inspect);
 g.addEventListener("pointerleave",()=>{marker.replaceChildren();notice()});
}
function notice(){by("inspect").textContent="3D RMSE by "+(outdoor()?"drive":"agent")+" · shared team frame"}
function draw(){
 width=maps.clientWidth;
 if(!width)return;
 maps.replaceChildren();maps.classList.toggle("split",focus===-2);
 const ids=data[s].tracks.map((_,i)=>i);
 if(focus===-2)ids.forEach(i=>panel([i],true));else panel(focus<0?ids:[focus],false);
 notice();
}
function update(){
 const d=data[s];
 if(root.hasAttribute("data-inspector")){
  const active=document.getElementById("scene").value;
  by("source").textContent=active===d.id
   ?"Same scene as the inspector · saved E28 results, independent of the selected check."
   :"Separate benchmark · these are not the paths of the selected recording.";
 }
 by("score").textContent=dist(d.error[m]);
 by("count").textContent=d.tracks.length+(outdoor()?" drives":" agents")+" · "+d.n.toLocaleString("en-US")+(s===1?" matched centres":" matched poses");
 by("axes").textContent=(outdoor()?"X / Y":"Z / X")+" axes in metres";
 by("notes").textContent=(outdoor()?"E25 · Image-based search. Gaps mark missing reference coverage.":"E28 · All frames scored. A, B and C differ in how they retrieve views.")+(s===1?"":" Paths sampled for display.")+" Individual errors use the same team fit.";
 buttons.replaceChildren();
 for(let i=-2;i<d.tracks.length;i++){
  const id=i<0?-3-i:i,t=d.tracks[id],b=document.createElement("button");
  b.type="button";b.className=t?"cm-series":"";b.setAttribute("aria-pressed",id===focus);
  if(t){
   b.style.setProperty("--series",ink(id));
   b.innerHTML='<span class="cm-dot"></span>'+t.name+" · "+dist(t.error[m]);
  }else b.textContent=id===-1?"Combined":"Separate";
  b.onclick=()=>{focus=id;for(const btn of buttons.children)btn.setAttribute("aria-pressed",btn===b);draw()};
  buttons.append(b);
 }
 draw();
}

 function choose(index){
  if(index<0)index=0;
  if((index<2)!==outdoor()){m=0;focus=-1}
  s=index;
  if(focus>=data[s].tracks.length)focus=-1;
  scene.selectedIndex=s;
  opts(model,variants[outdoor()?0:1],m);
  update();
 }
 opts(scene,data.map(d=>d.name),0);
 scene.onchange=()=>choose(scene.selectedIndex);
 model.onchange=()=>{m=model.selectedIndex;update()};
 const show=id=>choose(data.findIndex(d=>d.id===id));
 show(initial);
 new ResizeObserver(()=>{if(maps.clientWidth!==width)requestAnimationFrame(draw)}).observe(maps);
 return show;
}

const embedded=document.getElementById("trajectory-data");
if(embedded){
 const show=mount(JSON.parse(embedded.textContent),"room0");
 for(const a of document.querySelectorAll("a[data-path-scene]")){
  a.addEventListener("click",()=>show(a.dataset.pathScene));
 }
}else{
 // Keep the experiment's live controls and verification data independent.
 const toggle=document.getElementById("benchmark-paths");
 const recording=document.getElementById("scene");
 let viewer,lastRecording;
 const sync=()=>{
  if(!root.hidden&&viewer&&recording.value!==lastRecording){
   lastRecording=recording.value;
   viewer(lastRecording);
  }
 };
 recording.addEventListener("change",sync);
 toggle.onclick=async()=>{
  root.hidden=!root.hidden;
  toggle.setAttribute("aria-expanded",String(!root.hidden));
  if(root.hidden)return;
  if(!viewer){
   toggle.disabled=true;
   root.textContent="Loading benchmark paths…";
   try{
    const reply=await fetch("/api/inspect/trajectories.json");
    if(!reply.ok)throw Error();
    const data=await reply.json();
    lastRecording=recording.value;
    viewer=mount(data,lastRecording);
   }catch{
    root.textContent="Benchmark paths unavailable. Close and reopen to retry.";
   }finally{toggle.disabled=false}
  }
  sync();
 };
}
})();
