// The tabs present different studies, never new filters on the same denominator.
;(() => {
  const tabs=[...document.querySelectorAll('.tabset39 [role=tab]')];
  const panels=tabs.map(t=>document.getElementById(t.getAttribute('aria-controls')));
  const select=i=>{
    tabs.forEach((t,k)=>{
      t.tabIndex=k===i?0:-1;
      t.setAttribute('aria-selected',String(k===i));
      panels[k].hidden=k!==i;
    });
  };
  tabs.forEach((t,i)=>{
    t.addEventListener('click',()=>select(i));
    t.addEventListener('keydown',e=>{
      const dest={ArrowLeft:(i+tabs.length-1)%tabs.length,ArrowRight:(i+1)%tabs.length,Home:0,End:tabs.length-1}[e.key];
      if(dest===undefined)return;
      e.stopPropagation();e.preventDefault();
      select(dest);tabs[dest].focus();
    });
  });
  const locate=id=>{
    const target=document.getElementById(id);
    const i=panels.findIndex(p=>p.contains(target));
    if(i<0)return;
    select(i);
    if(target===panels[i])document.getElementById('question').scrollIntoView();
    else target.scrollIntoView();
  };
  addEventListener('hashchange',()=>locate(location.hash.slice(1)));
  for (const a of document.querySelectorAll('a[href^="#"]')) {
    a.addEventListener('click',()=>locate(a.hash.slice(1)));
  }
  if(location.hash)locate(location.hash.slice(1));
  // Move the existing SVG rather than cloning its marker IDs.
  const viewer=document.createElement('dialog');
  viewer.className='viewer42';
  viewer.setAttribute('aria-label','Expanded architecture diagram');
  viewer.innerHTML='<div><strong></strong><button class="btn dark" type="button">Close</button></div>';
  document.body.append(viewer);
  viewer.querySelector('button').onclick=()=>viewer.close();
  viewer.addEventListener('keydown',e=>e.stopPropagation());
  document.querySelectorAll('.scheme').forEach(figure=>{
    const trigger=document.createElement('button');
    trigger.type='button';
    trigger.className='expand42';
    trigger.textContent='Expand diagram';
    const scroll=figure.querySelector('.scheme-scroll');
    scroll.after(trigger);
    trigger.onclick=()=>{
      viewer.querySelector('strong').textContent=figure.closest('section').querySelector('h1,h2').textContent;
      viewer.append(scroll);
      viewer.onclose=()=>{figure.prepend(scroll);trigger.focus({preventScroll:true})};
      viewer.showModal();
    };
  });
})();
