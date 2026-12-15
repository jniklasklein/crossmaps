'use strict';
const $=id=>document.getElementById(id);
const esc=x=>String(x??'—').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const robot=r=>({rover_a:'Alpha',rover_b:'Bob',rover_c:'Carol'}[r]||r);
const method=m=>m==='semantic'?'MobileCLIP + geometry':'Geometry';
const meters=x=>Number.isFinite(x)?x.toFixed(3)+' m':'Unscored';
const table=(heads,rows)=>'<table class="data"><thead><tr>'+heads.map(h=>'<th>'+esc(h)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(v=>'<td>'+esc(v)+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
const uri=(route,params={})=>route+'?'+new URLSearchParams({recording:index,...params});
async function api(url,post=false){const res=await fetch(url,{method:post?'POST':'GET'});const d=await res.json();if(!res.ok)throw Error(d.error||'Request failed');return d}
function guard(fn){return (...args)=>Promise.resolve(fn(...args)).catch(e=>{$('error').textContent=e.message})}
let index=0,model,runs=[],groups=[],generation=0,prepTimer,liveTimer;
const reports=new Map();
async function report(id){if(!reports.has(id))reports.set(id,api(uri('/api/workspace/report',{id})));return reports.get(id)}
function select(id,options){const el=$(id),before=el.value;el.replaceChildren(...options.map(([v,label])=>new Option(label,v)));if(options.some(o=>o[0]===before))el.value=before}
function caption(r){return (r.full?'Full bag':'Historical slice')+' · '+method(r.mode)+' · '+r.count+' observations · '+r.date.replace('T',' ').slice(0,19)+' UTC'+(r.partial?' · Partial':'')}
function plot(id,xy,truth=[],label=''){
 const pts=xy.concat(truth);if(!pts.length)return '';
 const xs=pts.map(p=>p[0]),ys=pts.map(p=>p[1]),xmin=Math.min(...xs),xmax=Math.max(...xs),ymin=Math.min(...ys),ymax=Math.max(...ys);
 const scale=Math.min(295/Math.max(1,xmax-xmin),165/Math.max(1,ymax-ymin));
 const coords=a=>a.map(([x,y])=>[(170+(x-(xmin+xmax)/2)*scale).toFixed(2),(95-(y-(ymin+ymax)/2)*scale).toFixed(2)].join(',')).join(' ');
 const bar=10**Math.floor(Math.log10(80/scale));
 return '<figure><figcaption>'+esc(robot(id))+'</figcaption><svg viewBox="0 0 340 220" role="img" aria-label="XY trajectory"><polyline points="'+coords(xy)+'" fill="none" stroke="#1b7560" stroke-width="2.7"/><polyline points="'+coords(truth)+'" fill="none" stroke="#a15028" stroke-width="1.8" stroke-dasharray="5 3"/><path d="M12 202h'+bar*scale+'" stroke="currentColor"/><text x="12" y="197" font-size="11">'+bar+' m</text></svg><small>'+esc(label)+'</small></figure>'
}
let playbackTimer=null, timelines={};
function pausePlayback(){
 clearInterval(playbackTimer);playbackTimer=null;$('play').textContent='Play';
}
function nearestFrame(times,ms){
 let lo=0,hi=times.length;
 while(lo<hi){const mid=(lo+hi)>>1;if(times[mid]<ms)lo=mid+1;else hi=mid}
 const prev=Math.max(0,lo-1),next=Math.min(lo,times.length-1);
 return Math.abs(ms-times[prev])<=Math.abs(ms-times[next])?prev:next;
}
function clockLabel(ms){
 const tenths=Math.floor(ms/100);
 return Math.floor(tenths/600)+':'+String(Math.floor(tenths/10)%60).padStart(2,'0')+'.'+tenths%10;
}
const trackColors={rover_a:'#197452',rover_b:'#af5419',rover_c:'#385fb3'};
let moveMarkers=()=>{};
function referenceMap(tracks,hasReplay){
 moveMarkers=()=>{};
 const ids=Object.keys(tracks).sort();
 if(!ids.length){$('gnss').innerHTML='<h3>GNSS trajectories</h3><p class="note">No shared GNSS tracks available for this recording.</p>';return}
 let xmin=Infinity,xmax=-Infinity,ymin=Infinity,ymax=-Infinity;
 for(const segments of Object.values(tracks))for(const seg of segments)for(const [,x,y] of seg){
  xmin=Math.min(xmin,x);xmax=Math.max(xmax,x);ymin=Math.min(ymin,y);ymax=Math.max(ymax,y)
 }
 const scale=Math.min(640/Math.max(1,xmax-xmin),280/Math.max(1,ymax-ymin));
 const X=x=>350+(x-(xmin+xmax)/2)*scale,Y=y=>160-(y-(ymin+ymax)/2)*scale;
 const paths=ids.map(id=>tracks[id].map(seg=>{
  const line=seg.map(([,x,y])=>X(x).toFixed(2)+','+Y(y).toFixed(2)).join(' ');
  return seg.length===1?'<circle cx="'+X(seg[0][1])+'" cy="'+Y(seg[0][2])+'" r="1.5" fill="'+trackColors[id]+'"/>':'<polyline fill="none" stroke="'+trackColors[id]+'" stroke-width="1.7" points="'+line+'"/>'
 }).join('')).join('');
 const unit=10**Math.floor(Math.log10(95/scale));
 const bar=[5,2,1].find(n=>n*unit*scale<=95)*unit;
 $('gnss').innerHTML='<h3>GNSS trajectories</h3><figure><figcaption>'+ids.map(id=>'<b style="color:'+trackColors[id]+'">'+robot(id)+'</b>').join(' · ')+' · shared reference XY (metres)</figcaption><svg viewBox="0 0 700 350" aria-label="All rover trajectories in one reference frame" role="img">'+paths+
 ids.map(id=>'<circle id="fix-'+id+'" r="5" fill="'+trackColors[id]+'" stroke="white" stroke-width="2" visibility="hidden"/>').join('')+
 '<path d="M22 329h'+bar*scale+'" stroke="currentColor"/><text x="22" y="323" font-size="12">'+bar+' m</text></svg><small id="distances"></small></figure>';
 if(!hasReplay)return;
 moveMarkers=ms=>{
  const fixes={},missing=[];
  for(const id of ids){
   const marker=$('fix-'+id),seg=tracks[id].find(s=>s[0][0]<=ms&&ms<=s.at(-1)[0]);
   if(!seg){marker.setAttribute('visibility','hidden');missing.push(robot(id));continue}
   let lo=0,hi=seg.length-1;
   while(lo<hi){const mid=(lo+hi)>>1;if(seg[mid][0]<ms)lo=mid+1;else hi=mid}
   const b=seg[lo],a=seg[Math.max(0,lo-1)],f=b[0]===a[0]?0:(ms-a[0])/(b[0]-a[0]);
   const x=a[1]+f*(b[1]-a[1]),y=a[2]+f*(b[2]-a[2]);fixes[id]=[x,y];
   marker.setAttribute('cx',X(x));marker.setAttribute('cy',Y(y));marker.setAttribute('visibility','visible')
  }
  const labels=[];
  ids.forEach((a,i)=>ids.slice(i+1).forEach(b=>{if(fixes[a]&&fixes[b])labels.push(robot(a)+'–'+robot(b)+' '+Math.hypot(fixes[a][0]-fixes[b][0],fixes[a][1]-fixes[b][1]).toFixed(1)+' m')}));
  if(missing.length)labels.push('No GNSS at this time: '+missing.join(', '));
  $('distances').textContent=labels.join(' · ')
 };
}
function showTime(ms){
 const seek=$('seek');ms=Math.max(0,Math.min(+seek.max,Math.round(ms)));seek.value=ms;
 moveMarkers(ms);
 $('clock').textContent=clockLabel(ms)+' / '+clockLabel(+seek.max);
 for(const card of $('cameras').children){
  const id=card.dataset.robot,times=timelines[id],idx=nearestFrame(times,ms);
  const image=card.querySelector('img'),label=card.querySelector('figcaption');
  if(Math.abs(times[idx]-ms)>150){
   image.hidden=true;label.textContent=robot(id)+' · no nearby observation';continue;
  }
  image.hidden=false;
  const src=uri('/api/image',{window:model.full_window,robot:id,frame:idx,kind:$('view').value});
  if(image.getAttribute('src')!==src)image.src=src;
  label.textContent=robot(id)+' · frame '+(idx+1)+' · '+clockLabel(times[idx]);
 }
}
function initPlayback(frames){
 timelines=Object.fromEntries(Object.entries(frames).filter(([,rows])=>rows.length).map(([id,rows])=>[id,rows.map(r=>r.t)]));
 const ids=Object.keys(timelines).sort();if(!ids.length)return;
 $('cameras').innerHTML=ids.map(id=>'<figure data-robot="'+esc(id)+'"><img alt="'+esc(robot(id))+' camera frame"><figcaption></figcaption></figure>').join('');
 $('seek').max=Math.ceil(Math.max(...ids.map(id=>timelines[id].at(-1))));
 $('player').hidden=false;$('cameraPanel').hidden=false;showTime(0);
}
$('play').onclick=()=>{
 if(playbackTimer!==null){pausePlayback();return}
 const seek=$('seek'),start=+seek.value>=+seek.max?0:+seek.value,wall=performance.now();
 showTime(start);$('play').textContent='Pause';
 playbackTimer=setInterval(()=>{const ms=start+performance.now()-wall;showTime(ms);if(ms>=+seek.max)pausePlayback()},100);
};
$('seek').oninput=()=>{pausePlayback();showTime(+$('seek').value)};
$('view').onchange=()=>showTime(+$('seek').value);
document.addEventListener('visibilitychange',()=>{if(document.hidden)pausePlayback()});
async function load(i){
 pausePlayback();$('player').hidden=true;$('cameraPanel').hidden=true;$('gnss').replaceChildren();moveMarkers=()=>{};timelines={};
 const g=++generation;index=i;clearTimeout(prepTimer);$('error').textContent='';
 const d=await api(uri('/api/workspace'));if(g!==generation)return;model=d;
 select('recording',d.names.map((n,j)=>[String(j),n]));$('recording').value=i;
 const m=d.meta,stereo=Object.keys(m.topics).some(t=>t.includes('camera'));
 $('title').textContent=m.name;$('subtitle').textContent=m.path.split('/')[0]+' · '+(m.duration/60).toFixed(1)+' min · full recording'+(stereo?' · Alpha, Bob and Carol':'');
 const dash=new URL('/',location.href);dash.port=d.dashboard;$('dashboard').href=dash;$('dashboard').hidden=!d.dashboard;
 $('profile').innerHTML=table(['Rover','Left / right images','Reference samples'],['Alpha','Bob','Carol'].map((r,j)=>[r,['left','right'].map(s=>m.topics['/'+r+'/'+s+'_camera/compressed']??'—').join(' / '),d.references[['rover_a','rover_b','rover_c'][j]]?.count??'Unavailable']));
 $('topics').innerHTML=table(['ROS topic','Messages'],Object.entries(m.topics));
 $('prepare').hidden=!stereo||d.ready;$('prepare').disabled=false;$('progress').hidden=true;
 $('prep').textContent=d.ready?'Full recording ready':stereo?'Checking preparation…':'Published bag has no stereo inputs';
 $('odomBar').hidden=true;$('odomStatus').textContent=d.ready?'Odometry complete':stereo?'Waiting for odometry':'Stereo odometry unavailable';
 $('tracks').innerHTML='<p>Frame progress updates during replay. Each rover’s trajectory appears when its odometry checkpoint is saved.</p>';
 $('evaluate').disabled=!d.ready;$('runStatus').textContent='';$('graph').textContent='';$('cameras').innerHTML='';
 const cap=d.capacity,n=d.observations??['Alpha','Bob','Carol'].reduce((sum,r)=>sum+Math.min(...['left','right'].map(s=>m.topics['/'+r+'/'+s+'_camera/compressed']||0)),0);
 $('capacity').textContent=(d.ready?n+' prepared observations':'Up to '+n+' stereo observations')+' · backend limits: '+cap.max_keyframes+' keyframes, '+cap.max_submaps+' submaps, '+(cap.max_store_bytes/1024**3).toFixed(1)+' GiB. '+(n>cap.max_keyframes?'Keyframes are distributed across each rover’s complete track, including its first and last observations.':'');
 const tracks=await api(uri('/api/workspace/gnss'));if(g!==generation)return;referenceMap(tracks,d.ready);
 if(d.ready){
  const od=await api(uri('/api/workspace/odometry'));if(g!==generation)return;
  $('tracks').innerHTML=Object.entries(od).map(([id,t])=>plot(id,t.xy,t.truth,'ATE '+meters(t.rmse)+' · '+t.matched+'/'+t.total+' matched poses · '+(t.reason||'solid estimate / dashed ground truth'))).join('');
  const playback=await api(uri('/api/data',{window:d.full_window}));if(g!==generation)return;
  initPlayback(playback.frames);
 }else if(stereo)await preparation(false,g);
 if(g===generation)await history(g)
}
async function preparation(launch,g=generation){
 const s=await api(uri('/api/prepare',{scope:'full'}),launch);if(g!==generation)return;
 if(s.status==='ready')return load(index);
 const running=s.status==='running';$('prepare').disabled=running;$('prepare').textContent=s.status==='failed'?'Retry full recording':'Prepare full recording';
 $('prep').textContent=running?[s.stage,s.detail,...Object.entries(s.counts).map(([r,n])=>r+' '+n+'/'+s.targets[r])].filter(Boolean).join(' · '):s.status==='failed'?s.message:'Ready to prepare';
 const odometry=running&&s.stage.startsWith('Estimating odometry');
 const frames=odometry&&/^(\d+)\/(\d+) frames$/.exec(s.detail);
 $('odomBar').hidden=!odometry;
 if(frames){
  const done=Number(frames[1]),total=Number(frames[2]);
  $('odomBar').max=total;$('odomBar').value=done;
  $('odomStatus').textContent=s.stage+' · '+done.toLocaleString()+' / '+total.toLocaleString()+' frames ('+(100*done/total).toFixed(1)+'%)';
 }else{
  $('odomBar').removeAttribute('value');
  $('odomStatus').textContent=running?s.stage:s.status==='failed'?'Preparation interrupted':'Waiting for preparation';
 }
 $('progress').hidden=!running;
 if(running){$('progress').max=Object.values(s.targets).reduce((a,b)=>a+b,0);$('progress').value=Object.values(s.counts).reduce((a,b)=>a+b,0);
 if(Object.keys(s.tracks).length)$('tracks').innerHTML=Object.entries(s.tracks).map(([id,t])=>plot(id,t.xy,t.truth||[],t.count+' saved poses · '+(t.truth?.length?'sampled estimate / dashed ground truth':'local frame'))).join('');
 prepTimer=setTimeout(guard(()=>preparation(false,g)),3000)}
}
async function history(g=generation){
 const rows=await api(uri('/api/workspace/history'));if(g!==generation)return;runs=rows;
 select('runList',rows.map(r=>[r.id,caption(r)]));select('evidenceRun',rows.map(r=>[r.id,caption(r)]));
 const by=new Map();for(const r of rows){const key=[r.full,r.fingerprint,r.selection,r.config,r.revision].join('/');if(!by.has(key))by.set(key,[]);by.get(key).push(r)}
 groups=[...by.values()];select('comparison',groups.map((rs,i)=>[String(i),(rs[0].full?'Full bag':'Historical slice')+' · '+rs[0].count+' observations · '+rs[0].fingerprint.slice(0,8)+' · '+rs[0].date.slice(0,10)]));
 await Promise.all([showResult(),compare(),loss()])
}
async function showResult(){
 const id=$('runList').value,r=runs.find(x=>x.id===id);if(!r){$('result').textContent='No saved runs for this recording.';return}
 const d=await report(id);if($('runList').value!==id)return;
 $('result').innerHTML='<p>'+esc(d.capacity?'Partial coverage · '+d.capacity:'Evaluation completed')+'</p>'+
 table(['Rover','Input','Keyframes','Connected / retained','GT-matched connected','Shared 3D ATE'],Object.entries(d.robots).map(([id,v])=>[robot(id),v.input,v.retained,v.connected+'/'+v.retained,v.matched,meters(v.ate)]))+
 '<p class="note">One rigid fit on '+esc(robot(d.anchor||'unavailable reference'))+' is applied to all connected poses. Coverage is measured on retained keyframes.</p><p class="note">Input SHA-256 '+esc(r.fingerprint)+' · revision '+esc(r.revision||'unrecorded (historical run)')+'</p><div>'+d.artifacts.map(file=>'<a download="'+file+'" href="'+uri('/api/workspace/artifact',{id,file})+'">'+esc(file)+'</a>').join(' · ')+'</div>'
}
async function compare(){
 const group=groups[+$('comparison').value];if(!group){$('compare').textContent='Run both methods on the prepared bag to compare them.';return}
 const chosen=['geometry','semantic'].map(m=>group.find(r=>r.mode===m));const ds=await Promise.all(chosen.map(r=>r&&report(r.id)));if(group!==groups[+$('comparison').value])return;
 const metrics=[['Run',(_,i)=>chosen[i].partial?'Partial coverage':'Completed'],...['Proposals','Verified','Active loops'].map(k=>[k,d=>d.stages[k]]),['Runtime',d=>d.runtime.toFixed(1)+' s']];
 for(const id of Object.keys(Object.assign({},...ds.map(d=>d?.robots||{}))))metrics.push([robot(id)+' connected coverage',d=>{const v=d.robots[id];return v?v.connected+'/'+v.retained:'—'}],[robot(id)+' shared ATE',d=>meters(d.robots[id]?.ate)]);
 $('compare').innerHTML=table(['Latest matching runs','Geometry','Geometry + MobileCLIP'],metrics.map(([k,f])=>[k,...ds.map((d,i)=>d?f(d,i):'No matching run')]))
}
async function loss(){
 const id=$('evidenceRun').value;if(!id){$('loss').textContent='No verification evidence yet.';return}
 const d=await report(id);if(id!==$('evidenceRun').value)return;
 $('loss').innerHTML=table(['Stage','Candidates'],Object.entries(d.stages))+'<div id="categories"></div>';
 for(const [reason,v] of Object.entries(d.groups)){
 const details=document.createElement('details');details.innerHTML='<summary>'+esc(reason.replaceAll('_',' '))+' · '+v.count+'</summary>';
 details.ontoggle=()=>{if(!details.open||details.children.length>1)return;
 details.insertAdjacentHTML('beforeend','<p>Example '+esc(v.candidate)+' · '+esc(v.visual)+' visual matches · '+esc(v.depth)+' paired depths</p><div class="cameras">'+v.pair.map(p=>'<figure><img alt="Matched frame from '+esc(robot(p.robot))+'" src="'+uri('/api/workspace/frame',{id,...p})+'"><figcaption>'+esc(robot(p.robot))+' · '+esc(p.stamp)+'</figcaption></figure>').join('')+'</div>')};
 $('categories').append(details)}
}
function submapCoverage(s){
 const maps=s.submaps||[];
 if(!maps.length)return '';
 const counts=Object.entries({rover_a:'Alpha',rover_b:'Bob',rover_c:'Carol'}).map(([id,name])=>{
  const local=maps.filter(m=>m.robot_id===id);
  return [name,local.length,local.filter(m=>m.aligned&&m.T_world_submap).length];
 });
 return table(['Rover','Local submaps','Shown in world frame'],counts)
}
function liveMap(s){
 const maps=(s.submaps||[]).filter(m=>m.aligned&&m.T_world_submap);
 const pts=[];
 for(const m of maps){const T=m.T_world_submap;
  for(let i=0;i<(m.points||[]).length;i+=Math.max(1,Math.ceil(m.points.length/80))){
   const p=m.points[i];
   pts.push([T[0][3]+T[0][0]*p[0]+T[0][1]*p[1]+T[0][2]*p[2],T[1][3]+T[1][0]*p[0]+T[1][1]*p[1]+T[1][2]*p[2],m.robot_id]);
  }}
 if(!pts.length)return '<p>No connected submaps yet.</p>';
 const xs=pts.map(p=>p[0]),ys=pts.map(p=>p[1]),x0=Math.min(...xs),y0=Math.min(...ys),dx=Math.max(...xs)-x0,dy=Math.max(...ys)-y0,k=Math.min(480/Math.max(1,dx),170/Math.max(1,dy));
 return '<figure><figcaption>Connected submaps · world XY · Alpha green · Bob orange · Carol blue</figcaption><svg viewBox="0 0 520 200" role="img" aria-label="Live connected submap point cloud">'+pts.map(([x,y,r])=>'<circle r="1.5" cx="'+(260+(x-x0-dx/2)*k).toFixed(1)+'" cy="'+(100-(y-y0-dy/2)*k).toFixed(1)+'" fill="'+(r==='rover_a'?'#26745b':r==='rover_b'?'#ac6838':'#365fa6')+'"/>').join('')+'</svg></figure>'
}
async function live(){
 clearTimeout(liveTimer);if($('slam').hidden||!model?.dashboard)return;
 try{const s=await api(uri('/api/workspace/live'));if($('slam').hidden)return;if(s.batch_status)$('runStatus').textContent=s.batch_status;if(!$('slam').hidden)$('graph').innerHTML='<h3>'+esc(s.replay_label||'Awaiting evaluation')+'</h3>'+table(['Total local submaps','Active loops','Retained keyframes','Evidence storage'],[[s.submaps?.length??0,s.stats?.accepted_loops??0,s.stats?.keyframes??0,((s.stats?.store_bytes||0)/1024**2).toFixed(1)+' MiB']])+submapCoverage(s)+liveMap(s)+'<p><a target="_blank" href="'+$('dashboard').href+'">Open live map and inter-robot constraints ↗</a></p>'}finally{if(!$('slam').hidden)liveTimer=setTimeout(guard(live),3000)}
}
$('tabs').onclick=e=>{const tab=e.target.dataset.tab;if(!tab)return;if(tab!=='record')pausePlayback();for(const b of $('tabs').children){b.classList.toggle('active',b.dataset.tab===tab);$(b.dataset.tab).hidden=b.dataset.tab!==tab}if(tab==='slam')guard(live)();if(['analysis','history'].includes(tab))guard(history)()};
$('recording').onchange=guard(()=>load(+$('recording').value));$('prepare').onclick=guard(()=>preparation(true));
$('runList').onchange=guard(showResult);$('comparison').onchange=guard(compare);$('evidenceRun').onchange=guard(loss);
$('evaluate').onclick=guard(async()=>{
 const g=generation;$('evaluate').disabled=true;
 try{const s=await api(uri('/api/workspace/pair'),true);if(g===generation)$('runStatus').textContent=s.message}finally{if(g===generation)$('evaluate').disabled=false}
});
guard(()=>load(0))();
