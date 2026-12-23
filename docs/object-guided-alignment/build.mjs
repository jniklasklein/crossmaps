// The link and offline handout share the same source, including the illustrations.
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { strict as assert } from 'node:assert';
import { createHash } from 'node:crypto';
const root = new URL('./',import.meta.url);
const read = file=>readFileSync(new URL(file,root),'utf8');
const paths=JSON.parse(read('trajectories.json'));
assert.deepEqual(paths.map(d=>d.id),['kimera','kimera-centres','room0','room1','Office-2','Apart-0','Apart-2']);
for (const [i,d] of paths.entries()) {
  assert.equal(d.n,d.tracks.reduce((n,t)=>n+t.n,0));
  assert.equal(d.error.length,i<2?2:3);
  for(const t of d.tracks) {
    assert.equal(t.pred.length,d.error.length);
    assert(t.gt.length>0 && t.gt.length%2===0 && t.gt.length<=t.n*2);
    assert(t.pred.every(p=>p.length===t.gt.length));
    assert([t.gt,...t.pred].every(p=>p.every(Number.isSafeInteger)));
    assert(t.breaks.every(b=>b>0 && b<t.gt.length/2));
  }
  d.error.forEach((rmse,k)=>{
    const rms=Math.sqrt(d.tracks.reduce((sum,t)=>sum+t.n*t.error[k]**2,0)/d.n);
    assert(Math.abs(rms-rmse)<1e-6,'Inconsistent team fit for '+d.name);
  });
}
const esc = s => s.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
function mermaid(name, caption) {
  const mmd=read('diagrams/'+name+'.mmd'), svg=read('diagrams/'+name+'.svg').replace(/^[ \t]+$/gm,'');
  const digest=createHash('sha256').update(mmd).digest('hex');
  assert(svg.includes('data-source-sha256="'+digest+'"'), 'Rerender '+name+' via diagrams/render.mjs');
  assert(!/@import|<script|<foreignObject|\shref=/i.test(svg));
  return '<figure class="scheme scheme-'+name+'"><div class="scheme-scroll" tabindex="0" role="img" aria-label="'+esc(caption)+'">'+svg+
    '</div><details class="mmd"><summary>Mermaid source</summary><pre><code>'+esc(mmd)+'</code></pre></details></figure>';
}
const brief=read('brief.html').replace(/<!-- diagram:(\w+) (.+?) -->/g,(_,name,caption)=>mermaid(name,caption));
assert.equal((brief.match(/class="scheme /g)||[]).length,8);
const html = read('page.html')
  .replace('<!-- scientific-brief -->',()=>brief)
  .replace('<!-- trajectory-data -->',()=>'<script type="application/json" id="trajectory-data">'+JSON.stringify(paths).replaceAll('<','\\u003c')+'</script>')
  .replace('/* site-style */',()=>read('style.css')+'\n'+read('brief.css')+'\n'+read('trajectories.css'))
  .replace('/* site-illustrations */',()=>read('illustrations.js'))
  .replace('/* site-interactions */',()=>read('app.js')+'\n'+read('brief.js')+'\n'+read('trajectories.js'))
  .replace('/* site-playthrough */',()=>read('playthrough.js'));
const ids = [...html.matchAll(/\bid="([^"]+)"/g)].map(m=>m[1]);
assert(!html.includes('/* site-'), 'Unexpanded handout source');
assert(ids.includes('trajectory-data') && ids.includes('trajectory-maps'));
for (const part of ['film','transcript','film-seek','film-mode','film-title','film-caption','film-result','screen']) {
  assert(ids.includes(part),'Missing playthrough element: '+part);
}
assert(html.includes(read('playthrough.js')), 'Embed the walkthrough in the portable copy');
assert.equal(ids.length,new Set(ids).size,'Duplicate anchor');
for (const [,anchor] of html.matchAll(/href="#([^"]+)"/g)) assert(ids.includes(anchor),anchor);
assert(!/(?:<link |<script [^>]*src=|<img )/i.test(html),'Keep the handout self contained');
const chapters = [...html.matchAll(/<section [^>]*data-chapter="[^"]+"[^>]*>/g)].map(m=>m[0].match(/id="([^"]+)"/)[1]);
const menu = html.match(/<nav [^>]+>([\s\S]*?)<\/nav>/)[1];
assert.deepEqual([...menu.matchAll(/href="#([^"]+)"/g)].map(m=>m[1]),chapters,'Menu and presentation must agree');
assert(chapters.includes('primer') && chapters.length>=8);
assert.equal((brief.match(/role="tab"/g)||[]).length,6);
assert.equal((brief.match(/role="tabpanel"/g)||[]).length,6);
assert(brief.includes('<time datetime='), 'Save offline requires a date');
assert.equal((html.match(/aria-controls="maps-demo"/g)||[]).length,4,'Keep both outcomes in the map example');
assert(html.includes('id="revisions"') && html.includes('id="protocol"'));
const studies = [...html.matchAll(/<details class="study" id="e(\d+)"([^>]*)>/g)];
assert(studies.length >= 38, 'Preserve the full E0–E37 record');
assert.equal((html.match(/aria-controls="explain27"/g)||[]).length,6);
for(const cohort of ['maze','static','moving','transfer']) assert(ids.includes('tab27-'+cohort));
for (const tab of ['indoor','twins','maze','scenes']) {
  const panel = 'policy30-'+tab;
  assert(ids.includes(panel) && html.includes('aria-controls="'+panel+'"'));
  if (tab==='scenes') continue;
  const rows=html.split('id="'+panel+'"')[1].split('</table>')[0];
  const policies=['CL','V','P','G','S','R'];
  if (tab==='twins') policies.push('U','W','X','Y');
  assert.deepEqual([...rows.matchAll(/<th scope="row"><b>([A-Z]+)<\/b>/g)].map(m=>m[1]),policies);
}
for (let n=0; n<=5; n++) {
  const cohort='indoor29-'+n;
  assert(ids.includes(cohort) && html.includes('aria-controls="'+cohort+'"'));
  const arms=html.split('id="'+cohort+'"')[1].split('</table>')[0];
  assert.deepEqual([...arms.matchAll(/<th scope="row"><b>([AHQC]L?)<\/b>/g)].map(m=>m[1]),['A','H','Q','AL','HL','QL','CL']);
  const id='indoor28-'+n;
  assert(ids.includes(id) && html.includes('aria-controls="'+id+'"'));
  const table=html.split('id="'+id+'"')[1].split('</table>')[0];
  assert.equal([...table.matchAll(/<th scope="row"><b>([A-ER])<\/b>/g)].map(m=>m[1]).join(''),'ABCDER');
}
for (const [,number,attrs] of studies) {
  const date = attrs.match(/data-date="(\d{4}-\d{2}-\d{2})"/)?.[1];
  assert(date && Number.isFinite(Date.parse(date)) && new Date(date).toISOString().startsWith(date),
    'Missing or invalid study date for E'+number);
}
assert.deepEqual(studies.map(m=>Number(m[1])).sort((a,b)=>a-b), studies.map((_,i)=>i),
  'Experiment IDs must be unique and consecutive starting at E0');
for (const [,script] of html.matchAll(/<script>([\s\S]*?)<\/script>/g)) new Function(script);
mkdirSync(new URL('dist/',root),{recursive:true});
writeFileSync(new URL('dist/index.html',root),html);
console.log('Verified anchors, chapter count, single-file assets and scripts. Built dist/index.html.');
