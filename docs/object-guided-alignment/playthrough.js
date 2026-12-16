// An explanatory film, not an experiment. Motion is a pure function of the playhead.
(() => {
  const $ = id=>document.getElementById(id);
  const screen=$('screen'), player=screen.closest('.movie'), seek=$('film-seek');
  const live='Live coordinator', peer='Simulated link · E3', veto='Offline test · E2';
  const scenes=[
    ['Observe',live,'Two robots, no shared origin',
      'A and B enter a building at different times. Their cameras may see the same crate. Neither robot knows where the other started.',
      'Goal: place both maps in one coordinate system.'],
    ['',live,'Capture colour, depth and pose',
      'Each robot sends an image, aligned depth and its local camera pose at the moment of capture. Depth tells us how far each measured surface is from the camera.',
      'Without a trusted pose, the preview can continue while mapping waits.'],
    ['',live,'Find the visible parts',
      'EfficientSAM outlines regions called masks. DINOv2 and MobileCLIP2 describe their appearance with lists of numbers. A mask may cover only one face of the crate.',
      'A similar description is a clue, not an object ID.'],
    ['',live,'Lift pixels into 3D',
      'The camera calibration gives each pixel a direction. Its depth places the point along that ray. The capture pose places the point in A’s map.',
      'Nearby samples accumulate in small 3D cells called voxels.'],
    ['Remember',live,'Recognize a surface again',
      'A changes viewpoint. Projecting the existing surface into the new view helps match changing outlines by depth, overlap and appearance. Repeated support builds a local track.',
      'Several parts may belong to one local entity. Neighbours can stay separate.'],
    ['',live,'Keep the useful views',
      'A keyframe saves colour, depth, time, calibration and pose. Motion or better coverage can justify saving a new one. Nearby keyframes form a submap.',
      'A track can lead back to the images that measured it.'],
    ['Search',live,'Choose which images to test',
      'The coordinator compares whole images, 3D shape and surface features across the two memories. It normally checks two candidates immediately and can revisit others when idle.',
      'A high rank buys a check. It cannot confirm an alignment.'],
    ['Exchange',peer,'What if the link is slow?',
      'Here is an alternative to central streaming. A sends a compact description; B searches its own archive and replies with promising keyframe IDs.',
      'The robots do not need shared object names to ask for a view.'],
    ['',peer,'Fetch once, check again',
      'A requests colour and depth for frame B8. In a separate maze replay, A could reuse a download with another local view instead of fetching a second image.',
      'Both robots succeeded in 9 of 15 settings instead of 2. Image deliveries stayed at 120.'],
    ['Verify',live,'Fit the cameras together',
      'Back at the coordinator, matching pixel details and their depths suggest a rotation and translation. Some pixels stay out of the fit so they can test it afterwards.',
      'The fit must explain enough of both images, including visible depth.'],
    ['',veto,'Challenge a look-alike',
      'Test a rival frame, B41. The crate fits, but three separated surfaces project into space that B measured as empty. A hidden object would not count.',
      'Three conflicts can block this fit. Missing depth would be inconclusive.'],
    ['',veto,'Try the other candidate',
      'Return to B8. The plant and lamp match their predicted positions. Only the stool has moved, so there is just one conflict.',
      'No veto means keep testing. It does not mean “same place.”'],
    ['Align',live,'Check a changed viewpoint',
      'Use the camera poses to express each fit as a map alignment. When A moves, the camera fit changes, but the maps should still agree within 18 cm and 7°.',
      'Two compatible fits from distinct views can confirm a link in automatic mode.'],
    ['',live,'Connect the pose graph',
      'Each dot is a camera pose. Solid lines record local motion. The confirmed match adds a constraint between the paths. The optimizer adjusts connected poses together.',
      'The shared view changes. Neither robot’s navigation is rewritten.'],
    ['',live,'Build the shared map',
      'Reposition the stored surfaces using their updated poses. The two paths and the overlapping geometry now share coordinates. New conflicting evidence can reopen an automatic decision.',
      'A common map does not automatically merge the object records.'],
    ['',live,'Decide object identity separately',
      'Only now can we test whether the two crate records overlap in 3D and look alike. If the identity checks pass, a shared ID links the local records without deleting them.',
      'The map link and the object link can be revised separately.']
  ];
  const ink='#213658',blue='#2856db',amber='#bb5119',green='#087862',red='#bc3344',ice='#dfebff',sand='#ffead8',white='#fff';
  const many=(n,fn)=>Array.from({length:n},(_,i)=>fn(i)).join('');
  const box=(x,y,w,h,c,r=9,stroke='none')=>'<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="'+r+'" fill="'+c+'" stroke="'+stroke+'" stroke-width="2"/>';
  const dot=(x,y,r,c)=>'<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+c+'"/>';
  const path=(d,c,w=3,fill='none',dash='')=>'<path d="'+d+'" stroke="'+c+'" stroke-width="'+w+'" stroke-linejoin="round" stroke-linecap="round" fill="'+fill+'" stroke-dasharray="'+dash+'"/>';
  const line=(x,y,u,v,c,w=3,dash)=>path('M'+x+' '+y+'L'+u+' '+v,c,w,'none',dash);
  const label=(x,y,t,c=ink,size=24)=>'<text x="'+x+'" y="'+y+'" fill="'+c+'" font-size="'+size+'" text-anchor="middle" font-weight="620">'+t+'</text>';
  const at=(x,y,content,k=1)=>'<g transform="translate('+x+' '+y+') scale('+k+')">'+content+'</g>';
  const cue=(start,end,content,dx=0,dy=12,fade=1)=>'<g data-cue="'+[start,end,dx,dy,fade].join(',')+'">'+content+'</g>';
  const chip=(x,y,txt,c=blue,w=158)=>box(x-w/2,y-23,w,42,c,20)+label(x,y+5,txt,white,21);
  const tick=(x,y,ok=true)=>dot(x,y,18,ok?green:red)+at(x,y,path(ok?'M-8 0l6 6 11-13':'M-6 -6l12 12M-6 6l12-12',white,3.8));
  const packet=(y,reverse,name,start)=>line(200,y,560,y,'#b1c6e8',3,'6 7')+
    cue(start,start+.18,at(reverse?245:515,y,box(-19,-13,38,26,reverse?amber:blue,5)+line(-11,-5,9,-5,white,2)+line(-11,3,3,3,white,2)),reverse?270:-270,0)+
    cue(start,start+.09,label(380,y-14,name,ink,22));
  const crate=box(-55,-36,110,73,'#dda35a',4,'#925726')+many(3,i=>box(-51,-32+i*23,102,20,'#ffd998',2))+
    box(-47,-36,9,73,'#b97439',2)+box(38,-36,9,73,'#b97439',2)+box(-15,-24,30,7,'#673e24',3);
  const pot=path('M-16 -5H16L11 21H-11Z','#a95a31',2,'#de8256')+many(5,i=>'<ellipse rx="9" ry="25" transform="translate(0 -5) rotate('+(i*32-64)+') translate(0 -21)" fill="'+['#387e5d','#55aa78','#2e906d','#75bf89','#218165'][i]+'"/>');
  const lamp=line(0,0,0,-88,ink,5)+box(-20,0,40,6,ink,3)+path('M-24 -60H24L13 -92H-13Z','#dc9324',2,'#ffdc7f');
  const stool=path('M-15 -28L-20 1M15 -28L20 1','#6b4c37',6)+box(-23,-38,46,12,'#986543',4);
  const view=(x,y,k=1,shift=0,empty=false,moveStool=false)=>at(x,y,
    box(0,0,310,210,white,10,'#b5c8e3')+box(5,5,300,200,'#deebf7',7)+
    path('M5 145H305V201H5Z','none',0,'#c6d6ef')+line(6,145,304,145,'#9bafcf',4)+
    (empty?'':at(53,110,pot)+at(262,123,lamp)+at(moveStool?97:205,122,stool))+
    at(138+shift,145,crate)+box(15,15,32,5,white),k);
  const tower=(x,name,c)=>at(x,95,box(-73,-32,146,224,'#fff',14,'#c7d7ed')+
    label(0,8,'Rover '+name,c)+many(3,i=>box(-43,30+i*46,86,35,c,6)+dot(-26,47+i*46,4,white)+line(-7,47+i*46,26,47+i*46,white,3)));
  const two=(left,right,{empty=false,local=false}={})=>label(200,63,left,blue)+label(560,63,right,local?blue:amber)+
    view(45,93)+view(405,93,1,25,empty,!local);
  // Image coordinates in each view; reserve the last two observations for the check.
  const known=[[53,106,53],[193,181,218],[249,31,249],[138,158,163],[123,125,148],[262,63,262]];
  const features=(x,y,n,c)=>many(n,i=>box(x+14*i,y-((i*17)%47),10,18+((i*17)%47),c,3));
  const mask=box(83,109,110,73,'#476fee62',5,blue);
  function stage(i){
    const same=(x,y)=>at(x,y,crate,.7);
    if(i===0) return view(198,53,1.18)+cue(.1,.34,chip(101,329,'Rover A')+line(149,300,292,194,blue,3,'7 7'),-60,0)+
      cue(.24,.47,chip(659,329,'Rover B',amber)+line(608,300,435,194,amber,3,'7 7'),60,0)+
      cue(.5,.76,chip(380,345,'Same place?',ink,208));
    if(i===1) return view(45,88)+label(200,55,'Colour',blue)+cue(.08,.38,
      at(405,88,box(0,0,310,210,'#172950')+box(5,145,300,60,'#4c6dcc',3)+
      box(31,66,44,65,'#71a9cf')+box(242,32,40,96,'#71a9cf')+box(184,84,42,38,'#71a9cf')+
      box(83,109,110,73,'#a9f6ec',4)+label(138,153,'near',ink,22)+label(135,45,'far',white,22)))+
      label(560,55,'Depth',blue)+cue(.38,.66,chip(380,348,'One capture time · one pose',ink,367));
    if(i===2) return view(54,91)+at(54,91,cue(0,.15,mask)+cue(.12,.27,box(28,60,50,73,'#40976344',13,green))+
        cue(.2,.35,box(235,27,54,102,'#ed9f3a55',11,amber)))+
      label(207,57,'Pixel masks')+cue(.3,.57,line(247,235,422,146,blue,2,'5 7')+line(247,235,422,270,blue,2,'5 7')+
        features(442,140,17,blue)+label(557,78,'DINOv2',blue)+features(442,270,17,green)+label(557,208,'MobileCLIP2',green),48,0)+
      cue(.58,.8,label(380,356,'One feature vector per description'));
    if(i===3) return view(34,116,.84)+at(34,116,mask,.84)+label(164,81,'Image region',blue)+label(559,81,'Local 3D points',green)+
      many(4,j=>line(104+92*(j%2),208+61*(j>>1),455+132*(j%2),134+47*(j%2)+112*(j>>1),'#8bacee',1.8,'5 6'))+
      many(12,j=>cue(.04*j,.31+.04*j,many(8,k=>dot(455+j*12,134+j*4.3+k*16,4.6,blue)),-351-j*3,74-j*4))+
      many(7,j=>cue(.35+.04*j,.62+.04*j,many(8,k=>dot(600+j*12,175-j*6+k*16,4,green)),-240,0))+
      cue(.53,.8,label(380,365,'Depth + calibration + local pose'));
    if(i===4) return two('Earlier view','New viewpoint',{local:true})+at(45,93,mask)+
      cue(.1,.45,at(430,93,mask),-385,0)+cue(.47,.67,chip(185,348,'A · part 17')+chip(568,348,'A · part 17'))+
      cue(.62,.85,tick(606,198));
    if(i===5) return label(380,51,'A’s local memory')+
      many(3,j=>cue(.13*j,.13*j+.22,view(35+241*j,86,.676,j*14)+label(139+241*j,256,'Frame '+[12,16,24][j],ink,22)))+
      many(3,j=>cue(.48,.73,line(139+241*j,273,380,329,blue,2,'5 5')))+cue(.64,.83,chip(380,345,'Track 17',blue,164));
    if(i===6) return label(184,55,'A’s keyframe',blue)+view(34,96,.98)+label(567,55,'B’s archive',amber)+
      many(3,j=>cue(j*.11,.28+j*.11,view(443,74+j*90,.37,25,j!==1,true)+label(615,119+j*90,'B · '+[41,8,35][j],ink,21),75,0))+
      many(2,j=>cue(.4+j*.13,.60+j*.13,line(345,194,434,112+j*90,blue,3,'7 5')+tick(694,112+j*90)))+
      cue(.65,.82,label(380,376,'2 immediate checks · others can wait'));
    if(i===7 || i===8) return tower(115,'A',blue)+tower(645,'B',amber)+
      (i===7?packet(139,false,'View description',.04)+packet(229,true,'Candidate IDs',.36)+cue(.59,.83,label(380,359,'Only summaries so far',amber)):
      packet(129,false,'Request B · 8',.04)+packet(219,true,'Colour + depth',.29)+
      cue(.51,.73,view(203,283,.37)+view(441,283,.37,25,false,true)+label(380,332,'reuse',blue,21)));
    if(i===9) return two('A · 12','B · 8')+
      known.map(([x,y,u],j)=>cue(.075*j,.25+.075*j,
        dot(x+45,y+93,6,j<4?blue:green)+dot(u+405,y+93,6,j<4?amber:green)+
        line(x+45,y+93,u+405,y+93,j<4?blue:green,2,j<4?'5 5':''),0,0)).join('')+
      cue(.59,.79,chip(230,350,'Fit from matches',blue,240)+chip(531,350,'Held-out checks',green,240));
    if(i===10||i===11) return two('A · 12',i===10?'B · 41 · look-alike':'B · 8 · other view',{empty:i===10})+
      cue(.02,.2,tick(565,237))+
      [[53,99],[262,66],[205,103]].map(([x,y],j)=>cue(.10+.11*j,.35+.11*j,
        tick(x+405,y+93,i===11&&j!==2),-360,0)).join('')+
      cue(.61,.8,i===10?chip(380,350,'Veto · three conflicts',red,285):chip(380,350,'One conflict · keep testing',green,336));
    if(i===12) return two('A · 12 and 16','B · 8')+
      cue(.14,.41,view(78,116,.97,35),-35,0)+cue(.38,.60,tick(278,260)+tick(570,237))+
      cue(.54,.72,chip(380,361,'Map estimates differ by 7 cm and 2°',green,443));
    if(i===13){
      const road=(p,c)=>p.slice(1).map(([x,y],n)=>line(...p[n],x,y,c,5)).join('')+p.map(q=>dot(...q,11,c)).join('');
      return label(380,55,'Pose graph')+road([[89,274],[179,181],[271,181],[338,139]],blue)+
      cue(0,.15,at(0,0,cue(.37,.79,road([[371,262],[459,182],[568,183],[667,129]],amber),57,53,0)),0,0)+
      cue(.27,.58,'<line x1="271" y1="181" x2="371" y2="262" stroke="'+green+'" stroke-width="5" stroke-dasharray="6 7" data-cue=".37,.79,57,53,0"/>',0,0)+cue(.62,.85,tick(323,222))+
      label(380,368,'Blue and orange: motion · Green: map link',ink,22);
    }
    if(i===14){
      const cloud=c=>many(22,j=>dot(115+j*15,126,4,c)+dot(430+j*10,126+j*6,4,c))+
        many(14,j=>dot(249+j*8,196+j*3,4,c)+dot(249+j*8,241+j*3,4,c));
      return label(380,58,'Shared coordinates')+cloud(blue)+
        cue(.09,.71,at(4,5,cloud(amber))+path('M623 277L568 297L508 280L428 302',amber,5),83,60,0)+
        path('M76 312L152 269L188 288L243 302',blue,5)+
        cue(.59,.82,same(307,233)+at(411,195,pot)+at(165,196,lamp,.62))+
        cue(.67,.87,label(380,368,'Two local paths · one shared view'));
    }
    return two('A · local object','B · local object')+
      cue(.07,.43,at(45,93,mask)+at(430,93,mask))+
      cue(.31,.59,line(190,230,380,345,green,3,'7 5')+line(568,230,380,345,green,3,'7 5'))+
      cue(.55,.78,chip(380,349,'Shared crate',green,218)+tick(380,223));
  }

  const seconds=10, length=scenes.length*seconds, reduced=matchMedia('(prefers-reduced-motion: reduce)');
  const clock=t=>Math.floor(t/60)+':'+String(Math.floor(t%60)).padStart(2,'0');
  const chapters=[];
  let now=0, frame=0, last=0, current=-1, motion=[], playing=false;
  seek.max=String(length);
  scenes.forEach(([phase,mode,title,caption,outcome],index)=>{
    if(phase){
      const button=document.createElement('button');
      button.type='button';
      button.textContent=phase;
      button.onclick=()=>jump(index*seconds);
      player.querySelector('.film-jumps').append(button);
      chapters.push({index,button});
    }
    const item=document.createElement('li'), heading=document.createElement('strong');
    heading.textContent=title+' · '+mode;
    item.append(heading,document.createElement('br'),caption+' '+outcome);
    $('transcript').querySelector('ol').append(item);
  });
  function render(){
    const n=Math.min(scenes.length-1,Math.floor(now/seconds));
    if(n!==current){
      current=n;
      const [,mode,title,caption,outcome]=scenes[n];
      $('film-title').textContent=title;
      $('film-caption').textContent=caption;
      $('film-mode').textContent=(n+1)+' / '+scenes.length+'  ·  '+mode;
      $('film-result').textContent=outcome;
      screen.innerHTML=stage(n);
      motion=[...screen.querySelectorAll('[data-cue]')].map(node=>[node,...node.dataset.cue.split(',').map(Number)]);
      player.classList.toggle('alternate',mode!==live);
      chapters.forEach(({button,index},k)=>button.setAttribute('aria-pressed',String(index<=n&&(!chapters[k+1]||chapters[k+1].index>n))));
      $('step-back').disabled=n===0;
      $('step-forward').disabled=n===scenes.length-1;
    }
    const phase=reduced.matches||(!playing && now%seconds===0)?1:(now-n*seconds)/seconds;
    for(const [node,start,end,x,y,fade] of motion){
      const v=Math.max(0,Math.min(1,(phase-start)/(end-start))),u=v*v*(3-2*v);
      node.setAttribute('opacity',fade?Math.min(1,3*u):1);
      if(node.localName==='line'){
        node.setAttribute('x2',371+(1-u)*x);
        node.setAttribute('y2',262+(1-u)*y);
      }else node.setAttribute('transform','translate('+((1-u)*x)+' '+((1-u)*y)+')');
    }
    seek.value=String(now);
    const time=clock(now)+' / '+clock(length);
    if($('film-time').textContent!==time){
      $('film-time').textContent=time;
      seek.setAttribute('aria-valuetext',time+' · '+scenes[n][2]);
    }
  }
  function jump(t){
    now=Math.min(length,Math.max(0,t));
    last=0;
    if(now===length) play(false);
    else if(!playing) $('play').textContent=now?'Resume':'Play';
    render();
  }
  function tickFrame(stamp){
    if(!playing)return;
    const delta=last?Math.min(250,stamp-last):0;
    if(!last||delta>=33){
      last=stamp;
      now=Math.min(length,now+delta*Number($('film-rate').value)/1000);
      if(now>=length)play(false);
      render();
    }
    if(playing)frame=requestAnimationFrame(tickFrame);
  }
  function play(on){
    cancelAnimationFrame(frame);
    playing=on;
    if(on&&now>=length)now=0;
    $('play').textContent=on?'Pause':now===length?'Replay':now?'Resume':'Play';
    if(on){last=0;frame=requestAnimationFrame(tickFrame)}
  }
  $('play').onclick=()=>play(!playing);
  $('watch').addEventListener('click',()=>{jump(0);play(true)});
  $('step-back').onclick=()=>jump((current-1)*seconds);
  $('step-forward').onclick=()=>jump((current+1)*seconds);
  seek.oninput=()=>jump(Number(seek.value));
  document.addEventListener('visibilitychange',()=>{if(document.hidden&&playing)play(false)});
  new IntersectionObserver(([entry])=>{if(!entry.isIntersecting&&playing)play(false)}).observe(player);
  render();
})();
