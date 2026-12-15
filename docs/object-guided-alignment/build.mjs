// The link and offline handout share the same source, including the illustrations.
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { strict as assert } from 'node:assert';
const root = new URL('./',import.meta.url);
const read = file=>readFileSync(new URL(file,root),'utf8');
const html = read('page.html')
  .replace('/* site-style */',()=>read('style.css'))
  .replace('/* site-illustrations */',()=>read('illustrations.js'))
  .replace('/* site-interactions */',()=>read('app.js'));
const ids = [...html.matchAll(/\bid="([^"]+)"/g)].map(m=>m[1]);
assert.equal(ids.length,new Set(ids).size,'Duplicate anchor');
for (const [,anchor] of html.matchAll(/href="#([^"]+)"/g)) assert(ids.includes(anchor),anchor);
assert(!/(?:<link |<script [^>]*src=|<img )/i.test(html),'Keep the handout self contained');
assert.equal((html.match(/data-chapter=/g)||[]).length,7);
assert(html.includes('id="revisions"') && html.includes('id="protocol"'));
for (const [,script] of html.matchAll(/<script>([\s\S]*?)<\/script>/g)) new Function(script);
mkdirSync(new URL('dist/',root),{recursive:true});
writeFileSync(new URL('dist/index.html',root),html);
console.log('Verified anchors, chapter count, single-file assets and scripts. Built dist/index.html.');
