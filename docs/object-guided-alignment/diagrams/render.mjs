// Optional authoring step only. Checked-in SVGs keep preview, offline and hosted builds identical.
import { readFileSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
const {renderMermaidSVG} = await import(process.argv[2] || 'beautiful-mermaid');
for (const name of ['system','local','architecture','retrieval','hybrid','exchange','alignment','identity']) {
  const path = ext => new URL('./'+name+'.'+ext, import.meta.url);
  const source = readFileSync(path('mmd'),'utf8');
  const hash = createHash('sha256').update(source).digest('hex');
  // No network fonts, global SVG selectors, duplicated markers, or framework data attributes.
  const key = 'cm-'+name;
  const svg = renderMermaidSVG(source, {
    font:'Arial', bg:'#ffffff', fg:'#14264b', line:'#637ca4', accent:'#3155a3',
    border:'#90a8d7', surface:'#f0f5ff', muted:'#425d86',
    layerSpacing:26, padding:14, nodeSpacing:23
  }).replace(/[ \t]*@import[^\n]+/g,'')
    .replace(/<svg /, '<svg class="'+key+'" data-source-sha256="'+hash+'" ')
    .replace(/\n  text \{/g,'\n  .'+key+' text {').replace(/\n  svg \{/g,'\n  .'+key+' {')
    .replace(/\bid="/g,'id="'+key+'-').replaceAll('url(#','url(#'+key+'-')
    .replace(/rx="0" ry="0"/g,'rx="6" ry="6"');
  if (/<script|@import|<foreignObject|\shref=/i.test(svg)) throw Error('Unexpected nonportable diagram');
  writeFileSync(path('svg'), svg+'\n');
  console.log(name, svg.match(/viewBox="[^"]+"/)[0]);
}
