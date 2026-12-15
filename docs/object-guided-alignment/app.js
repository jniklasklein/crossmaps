(() => {
  const $ = id=>document.getElementById(id);
  const chapters = [...document.querySelectorAll('main section')];
  const nav = [...document.querySelectorAll('nav a')];
  const deck = $('deck'), control = $('present');
  const presentLabel = control.innerHTML;
  let index = 0;
  // Save a clean, self-contained copy even from inside presentation mode.
  const source = document.documentElement.cloneNode(true);
  source.querySelector('#studio').replaceChildren();
  $('save').onclick = () => {
    const link = document.createElement('a');
    link.href = URL.createObjectURL(new Blob(['<!doctype html>\n', source.outerHTML], {type:'text/html;charset=utf-8'}));
    link.download = 'CrossMaps-research-plan-'+document.querySelector('time').dateTime+'.html';
    document.body.append(link); link.click(); link.remove();
    setTimeout(()=>URL.revokeObjectURL(link.href),30000);
  };
  function track(){
    if (deck.hidden) {
      index = chapters.reduce((n,el,i)=>el.getBoundingClientRect().top<=window.innerHeight*.32?i:n,0);
      if (window.innerHeight+window.scrollY >= document.body.scrollHeight-4) index=chapters.length-1;
    }
    nav.forEach((a,i)=>i===index?a.setAttribute('aria-current','location'):a.removeAttribute('aria-current'));
  }
  function show(n, target){
    index = Math.max(0, Math.min(n,chapters.length-1));
    chapters.forEach((c,i)=>c.hidden=!deck.hidden && i!==index);
    $('prev').disabled = index===0;
    $('next').textContent = index===chapters.length-1?'Finish':'Next';
    $('counter').textContent = (index+1)+' / '+chapters.length+' · '+chapters[index].dataset.chapter;
    if(target?.tagName==='DETAILS')target.open=true;
    (target||chapters[index]).scrollIntoView({block:'start'});
    track();
  }
  function mode(on){
    deck.hidden=!on;
    document.body.classList.toggle('presenting',on);
    if(on)control.textContent='Exit presentation';
    else control.innerHTML=presentLabel;
    show(index);
  }
  control.onclick=()=>mode(deck.hidden);
  $('prev').onclick=()=>show(index-1);
  $('next').onclick=()=>index===chapters.length-1?mode(false):show(index+1);
  document.addEventListener('keydown',e=>{
    if(deck.hidden||e.altKey||e.ctrlKey||e.metaKey)return;
    if(e.key==='Escape')mode(false);
    if(e.key==='ArrowRight'||e.key==='ArrowLeft'){
      e.preventDefault(); show(index+(e.key==='ArrowRight'?1:-1));
    }
  });
  function go(hash){
    const target=$(hash.slice(1)), chapter=target?.closest('section');
    if(chapter)show(chapters.indexOf(chapter),target);
  }
  for(const a of document.querySelectorAll('a[href^="#"]')){
    a.addEventListener('click',e=>{
      if(!deck.hidden || a.hash===location.hash){
        e.preventDefault();go(a.hash);
      }else if($(a.hash.slice(1))?.tagName==='DETAILS')$(a.hash.slice(1)).open=true;
    });
  }
  addEventListener('scroll',track,{passive:true});
  addEventListener('resize',track);
  addEventListener('hashchange',()=>go(location.hash));
  if(location.hash)go(location.hash);else track();
  // Small deterministic voting example. No imagery or trial data is loaded.
  const toggles = [...document.querySelectorAll('.interactive input')];
  function vote(){
    const available = toggles.filter(x=>x.checked && x.value!=='on').map(x=>x.value);
    const rows = [...document.querySelectorAll('[data-vote]')];
    rows.forEach(row=>row.classList.toggle('off',!available.includes(row.dataset.vote)));
    const rankings = [41,63,88].map(id=>{
      const votes=rows.filter(row=>available.includes(row.dataset.vote)&&row.lastChild.textContent.includes(String(id))).length;
      return {id,score:id===63 && $('opposite').checked?votes/2:votes};
    }).sort((a,b)=>b.score-a.score);
    $('ranking').innerHTML=rankings.map(({id,score})=>
      `<div>B${id}<span><i style="width:${100*score/3}%"></i></span><b>${score}</b></div>`).join('');
    const best=rankings.filter(r=>r.score===rankings[0].score);
    $('demoResult').textContent= !best[0].score?'No votes. Fall back to whole-image retrieval or wait.':
      best.length>1?'Tie: '+best.map(r=>'B'+r.id).join(', ')+'. Look for a view that separates these candidates.':
      'Check A17 with B'+best[0].id+' first. Only the RGB-D check can estimate a pose for this pair.';
  }
  toggles.forEach(t=>t.onchange=vote);
  $('resetDemo').onclick=()=>{toggles.forEach(t=>t.checked=t.defaultChecked);vote()};
  vote();
})();
