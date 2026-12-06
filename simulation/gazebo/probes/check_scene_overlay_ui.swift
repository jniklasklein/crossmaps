// Optional read-only Safari-engine integration test for a live two-source dashboard.
// Usage: swift check_scene_overlay_ui.swift http://127.0.0.1:8767
import Cocoa
import WebKit

guard CommandLine.arguments.count == 2, let url=URL(string:CommandLine.arguments[1]),
      url.scheme=="http", url.host=="127.0.0.1" else {exit(2)}
let app=NSApplication.shared
app.setActivationPolicy(.accessory)
let conf=WKWebViewConfiguration()
let instrumentation = """
window.qaScene={state:null,graphs:new Map(),draws:0,errors:[],http:[],log:{}};
const q=window.qaScene,entry=window.fetch;
window.fetch=async function(...args){
  const res=await entry.apply(this,args),p=new URL(res.url).pathname;
  if(p==='/api/state'||p==='/api/scene-overlay'){
    if(p==='/api/scene-overlay'){q.http.push(res.status);q.http=q.http.slice(-8);}
    if(res.ok)res.clone().json().then(x=>{if(p==='/api/state')q.state=x;else{
      q.graphs.set(x.revision,x);if(q.graphs.size>4)q.graphs.delete(q.graphs.keys().next().value);
    }}).catch(()=>{});
  }return res;
};
const fill=CanvasRenderingContext2D.prototype.fill;
CanvasRenderingContext2D.prototype.fill=function(...args){
  if(this.canvas.id==='map-poses'&&['#ffca60','#8faaca'].includes(String(this.fillStyle).toLowerCase()))q.draws++;
  return fill.apply(this,args);
};
window.addEventListener('error',e=>{if(e.message)q.errors.push(e.message)});
"""
conf.userContentController.addUserScript(WKUserScript(source:instrumentation,injectionTime:.atDocumentStart,forMainFrameOnly:true))
let view=WKWebView(frame:NSRect(x:0,y:0,width:1200,height:850),configuration:conf)
let win=NSWindow(contentRect:view.frame,styleMask:[.borderless],backing:.buffered,defer:false)
win.contentView=view
// Keep requestAnimationFrame active without taking keyboard focus from Gazebo.
win.orderBack(nil)
view.load(URLRequest(url:url))
let steps=[
    // Check numbers against the actual state reply, not just number-shaped text.
    """
    if(!q.state||!el('connection')?.textContent.startsWith('Coordinator connected')||!el('show-scene-graph'))return false;
    let c=q.state.shared_identity_counts,x=[c?.confirmed_ids,c?.source_local_ids,c?.participating_rovers];
    if(!x.every(Number.isSafeInteger)||!['live-id-count','live-id-members','live-id-rovers'].every((k,i)=>el(k).textContent===String(x[i])))return false;
    if(!el('live-id-context').textContent.startsWith('Live map'))return false;
    q.log.counts=x;el('show-scene-graph').click();return true;
    """,
    """
    const m=el('graph-node'),s=q.state,g=s&&q.graphs.get(s.revision);
    if(!g||m.disabled||el('graph-controls').hidden||!q.draws||m.options.length<=1)return false;
    if(g.generation!==s.map_generation||g.sessions.rover_a!==s.robots.find(r=>r.robot_id==='rover_a')?.session_id)return false;
    const id=m.options[1].value,n=g.nodes.find(x=>x.id===id);if(!n)return false;
    m.value=id;m.dispatchEvent(new Event('change'));const detail=el('graph-inspect').textContent;
    if(!detail.includes(n.id)||!detail.includes(n.capture_count+' captures')||!detail.includes('co-observed neighbors'))throw Error('Selected node detail did not match measured graph node: '+detail);
    q.log.combined={revision:s.revision,nodes:m.options.length-1,id,draws:q.draws};
    document.querySelector('#source-tabs [data-source="rover_a"]').click();return true;
    """,
    """
    const s=q.state,g=s&&q.graphs.get(s.revision),m=el('graph-node');
    if(!g||m.disabled||m.options.length<=1||!document.querySelector('#source-tabs [data-source="rover_a"].active'))return false;
    const eligible=g.nodes.filter(n=>n.measured_geometry?.some(v=>v.frame==='local'&&v.robot_id==='rover_a'&&v.session_id===g.sessions.rover_a&&v.captures>0));
    const ids=new Set(eligible.map(n=>n.id));if(![...m.options].slice(1).every(o=>ids.has(o.value)))return false;
    m.value=m.options[1].value;m.dispatchEvent(new Event('change'));
    if(!el('graph-inspect').textContent.includes(m.value))throw Error('Wrong rover-local graph node detail');
    q.log.roverA={revision:s.revision,nodes:m.options.length-1};
    el('show-scene-graph').click();return true;
    """,
    """
    if(el('show-scene-graph').checked||!el('graph-controls').hidden||el('graph-inspect').textContent||el('graph-node').options.length!==1)return false;
    if(q.errors.length)throw Error(q.errors.slice(-2).join('; '));return true;
    """
]
let diagnostic="JSON.stringify({log:window.qaScene?.log,draws:window.qaScene?.draws,status:document.querySelector('#graph-status')?.textContent,revision:window.qaScene?.state?.revision,graphs:[...(window.qaScene?.graphs?.keys()||[])],http:window.qaScene?.http,errors:window.qaScene?.errors})"
var stage=0,inflight=false
let deadline=Date().addingTimeInterval(120)
let timer=Timer.scheduledTimer(withTimeInterval:0.30,repeats:true){_ in
    if inflight{return}
    if Date()>deadline {inflight=true;view.evaluateJavaScript(diagnostic){v,_ in print("Timed out at step \(stage):",v ?? "no document");exit(1)};return}
    inflight=true
    view.evaluateJavaScript("(()=>{const q=window.qaScene,el=id=>document.getElementById(id);if(!q)return false;"+steps[stage]+"})()"){v,e in
        inflight=false
        if let e=e {print("Step \(stage):",e.localizedDescription);exit(1)}
        if (v as? Bool)==true {stage+=1;if stage==steps.count{
            inflight=true;view.evaluateJavaScript(diagnostic){v,_ in print("WebKit validated live counts, map nodes, source selection and clearing:",v ?? "");exit(0)}
        }}
    }
}
app.run()
