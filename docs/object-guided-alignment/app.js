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
  // Recorded aggregates only. MB and end time account for the full queue.
  const linkRows = {"2-100":[["Replicate all",37347413,124,0,0,1,0,2987.793],["No context",24097160,124,0,1,0,2,1928.273],["Dense pull",27082367,124,0,0,1,0,2167.089],["Split · RGB",26304366,124,0,0,1,0,2104.849],["Split · gray",9859163,124,0,0,1,0,789.233],["Gray · two total",9859163,124,0,0,1,0,789.233],["Gray · reciprocal",8909901,70,0,0,1,0,713.292]],
    "2-500":[["Replicate all",37347413,124,0,0,1,0,597.559],["No context",24097160,124,0,2,0,2,386.055],["Dense pull",27082367,124,0,0,1,0,433.818],["Split · RGB",26304294,124,0,0,1,0,421.369],["Split · gray",9859127,124,1,0,1,0,158.246],["Gray · two total",9859127,124,1,0,1,0,158.246],["Gray · reciprocal",8909901,70,1,0,1,0,143.058]],
    "2-1000":[["Replicate all",37347413,124,1,0,1,0,298.779],["No context",24097160,124,0,2,0,2,193.277],["Dense pull",27082367,124,0,0,1,0,217.159],["Split · RGB",26304330,124,1,0,1,0,210.935],["Split · gray",9859055,124,1,0,1,0,79.452],["Gray · two total",9859055,124,1,0,1,0,79.452],["Gray · reciprocal",8909865,70,1,0,1,0,81.962]],
    "2-5000":[["Replicate all",37347413,124,1,0,1,0,64.025],["No context",24097160,124,0,2,0,2,62.502],["Dense pull",27082367,124,1,0,1,0,62.503],["Split · RGB",26304222,124,1,0,1,0,62.563],["Split · gray",9859055,124,1,0,1,0,62.563],["Gray · two total",9859055,124,1,0,1,0,62.563],["Gray · reciprocal",8909793,70,1,0,1,0,62.566]],
    "3-100":[["Replicate all",106554188,356,0,0,2,3,8524.335],["No context",66259378,356,0,2,0,6,5301.25],["Dense pull",72567743,356,0,0,2,3,5805.919],["Split · RGB",71938085,356,0,0,2,3,5755.547],["Split · gray",26777982,356,0,0,2,3,2142.739],["Gray · two total",22036343,181,0,0,3,1,1763.407],["Gray · reciprocal",19390620,121,0,0,3,1,1551.75]],
    "3-500":[["Replicate all",106554188,356,0,2,2,3,1704.867],["No context",66259378,356,0,6,0,6,1060.65],["Dense pull",72567743,356,0,0,2,3,1161.584],["Split · RGB",71937941,356,0,0,2,3,1151.507],["Split · gray",26777946,356,0,1,2,3,428.947],["Gray · two total",22036271,181,0,1,3,1,353.08],["Gray · reciprocal",19390548,121,1,1,3,1,310.749]],
    "3-1000":[["Replicate all",106554188,356,0,2,2,3,852.434],["No context",66259378,356,0,6,0,6,530.575],["Dense pull",72567743,356,0,1,2,3,581.042],["Split · RGB",71937977,356,0,2,2,3,576.004],["Split · gray",26777838,356,1,3,2,3,214.723],["Gray · two total",22036271,181,2,1,3,1,176.79],["Gray · reciprocal",19390548,121,3,1,3,1,155.624]],
    "3-5000":[["Replicate all",106554188,356,2,3,2,3,170.487],["No context",66259378,356,0,6,0,6,106.515],["Dense pull",72567743,356,2,3,2,3,116.608],["Split · RGB",71937869,356,2,3,2,3,115.601],["Split · gray",26777694,356,2,3,2,3,62.626],["Gray · two total",22036055,181,3,1,3,1,62.844],["Gray · reciprocal",19390368,121,3,1,3,1,63.009]],
    "4-100":[["Replicate all",208293621,696,0,0,2,6,16663.49],["No context",119593522,696,0,1,0,12,9567.982],["Dense pull",130695572,696,0,0,2,6,10456.146],["Split · RGB",131068859,696,0,0,2,6,10486.009],["Split · gray",49529895,696,0,0,2,6,3962.892],["Gray · two total",35060042,237,0,0,5,2,2805.303],["Gray · reciprocal",32843098,175,0,0,5,2,2627.948]],
    "4-500":[["Replicate all",208293621,696,0,0,2,6,3332.698],["No context",119593522,696,0,7,0,12,1913.996],["Dense pull",130695572,696,0,0,2,6,2091.629],["Split · RGB",131068607,696,0,0,2,6,2097.598],["Split · gray",49529931,696,0,2,2,6,792.979],["Gray · two total",35060006,237,0,1,5,2,561.46],["Gray · reciprocal",32843062,175,0,1,5,2,525.989]],
    "4-1000":[["Replicate all",208293621,696,0,3,2,6,1666.349],["No context",119593522,696,0,8,0,12,957.248],["Dense pull",130695572,696,0,0,2,6,1046.065],["Split · RGB",131068679,696,0,0,2,6,1049.049],["Split · gray",49529751,696,0,4,2,6,396.738],["Gray · two total",35060006,237,0,1,5,2,280.98],["Gray · reciprocal",32843098,175,0,1,5,2,263.245]],
    "4-5000":[["Replicate all",208293621,696,1,6,2,6,333.27],["No context",119593522,696,0,12,0,12,191.85],["Dense pull",130695572,696,0,5,2,6,209.613],["Split · RGB",131068679,696,1,6,2,6,210.21],["Split · gray",49529499,696,2,6,2,6,79.963],["Gray · two total",35059682,237,5,2,5,2,63.543],["Gray · reciprocal",32842774,175,5,2,5,2,63.559]]};
  function showLinks(){
    const n = $('fleet').value, rate = $('airtime').value;
    const records = linkRows[n+'-'+rate];
    $('wire-title').textContent = n+' rovers · '+n*(n-1)+' possible directions · '+rate+' kb/s shared';
    const max = Math.max(...records.map(r=>r[1]));
    $('wire-body').replaceChildren(...records.map(([name,bytes,jobs,c,w,fc,fw,end])=>{
      const row = document.createElement('tr');
      if(name==='Split · gray')row.className='chosen';
      const label = document.createElement('th');
      label.scope='row';label.textContent=name;row.append(label);
      row.style.setProperty('--load',100*bytes/max+'%');
      for(const value of [(bytes/1e6).toFixed(2),jobs,c+' / '+w,fc+' / '+fw,end.toFixed(1)]){
        row.insertCell().textContent=value;
      }
      return row;
    }));
  }
  $('fleet').onchange=$('airtime').onchange=showLinks;
  showLinks();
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
