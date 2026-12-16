// Explanatory vector model, with coordinates in drawing units (not a measured map).
function drawStudio(host) {
  const ink='#29405d', blue='#325af3', orange='#ed692e';
  // Rotate each rover on the ground plane, before isometric projection.
  let heading=0;
  const p=(x,y,z=0)=>{
    const c=Math.cos(heading),s=Math.sin(heading), a=c*x-s*y,b=s*x+c*y;
    return [380+35*(a-b),117+17.5*(a+b)-36*z];
  };
  const pt=(...v)=>p(...v).map(a=>+a.toFixed(2)).join(',');
  const ps=list=>list.map(v=>pt(...v)).join(' ');
  let out = `<defs>
    <filter id="studioBlur" x="-80%" y="-80%" width="260%" height="260%"><feGaussianBlur stdDeviation="6"/></filter>
    <linearGradient id="wood"><stop stop-color="#f8d298"/><stop offset="1" stop-color="#d68c4f"/></linearGradient>
    <linearGradient id="pot"><stop stop-color="#f5ab70"/><stop offset=".45" stop-color="#e58248"/><stop offset="1" stop-color="#ad4926"/></linearGradient>
    <linearGradient id="shade"><stop stop-color="#ffebae"/><stop offset=".5" stop-color="#ffca64"/><stop offset="1" stop-color="#f0942e"/></linearGradient>
    <linearGradient id="floor" x2="0.6" y2="1"><stop stop-color="#dce4f2"/><stop offset=".55" stop-color="#f2f5fb"/><stop offset="1" stop-color="#e6eaf4"/></linearGradient>
    <linearGradient id="tyre"><stop stop-color="#4c5975"/><stop offset="1" stop-color="#1b2840"/></linearGradient>
    <linearGradient id="glass" x2=".6" y2="1"><stop stop-color="#afd7fa"/><stop offset="1" stop-color="#f4fbff"/></linearGradient>
  </defs>`;
  function poly(points,c,extra=''){out+=`<polygon points="${ps(points)}" fill="${c}" ${extra}/>`}
  function line(a,b,c,w=1,extra=''){out+=`<polyline points="${ps([a,b])}" stroke="${c}" stroke-width="${w}" stroke-linecap="round" fill="none" ${extra}/>`}
  function disk(x,y,z,rx,ry,c,extra=''){let [u,v]=p(x,y,z);out+=`<ellipse cx="${u}" cy="${v}" rx="${rx}" ry="${ry}" fill="${c}" ${extra}/>`}
  function shadow(x,y,rx,ry){disk(x,y,.01,rx,ry,'#192954','opacity=".21" filter="url(#studioBlur)"')}
  const wall=['#fff','#e3eaf7','#c2cfe3'],birch=['#ffdda5','#ebb575','#c88145'],steel=['#566781','#34425e','#1c2943'];
  function box(x,y,z,w,h,d,[top,front,side]) {
    const a=x+w,b=y+h,t=z+d;
    out+='<g stroke="#303b5b" stroke-opacity=".14" stroke-width=".8" stroke-linejoin="round">';
    poly([[x,b,z],[a,b,z],[a,b,t],[x,b,t]],front);
    poly([[a,y,z],[a,b,z],[a,b,t],[a,y,t]],side);
    poly([[x,y,t],[a,y,t],[a,b,t],[x,b,t]],top);
    out+='</g>';
  }
  function tube(x,y,z,r,h,c,top){
    let [u,v]=p(x,y,z);
    out+=`<path d="M${u-r} ${v-h} h${2*r} v${h} a${r} ${r*.47} 0 0 1 ${-2*r} 0 Z" fill="${c}"/>`;
    disk(x,y,z+h/36,r,r*.47,top);
  }
  // Survey grid, slab and two cutaway walls
  for(let i=-6;i<17;i++){
    line([i,-5,-.4],[i,15,-.4],'#dce4f4',.85);
    line([-5,i,-.4],[15,i,-.4],'#dce4f4',.85);
  }
  poly([[0,0,-.8],[10,0,-.8],[10,10,-.8],[0,10,-.8]],'#41588a','filter="url(#studioBlur)" opacity=".18"');
  box(0,0,-.36,10,10,.36,['url(#floor)','#d1d9e8','#aebfd8']);
  for(let i=1;i<10;i++){
    line([0,i],[10,i],'#fff',1.45);line([i,0],[i,10],'#fff',1.45);
  }
  box(0,0,0,.24,7.3,2.7,wall);
  box(.24,0,0,4,.24,2.7,wall);
  box(5.35,0,0,3.8,.24,2.7,wall);
  box(4.24,0,2.26,1.11,.24,.44,wall);
  box(.24,.24,0,.12,7,.16,wall);
  box(.24,.24,0,4,.09,.16,wall);
  box(5.35,.24,0,3.8,.09,.16,wall);
  // Window with blue glass, mullions and sill
  box(.241,4.52,.83,.04,2.32,1.42,['#fff','#fff','url(#glass)']);
  for(let y of [4.5,5.64,6.8])box(.28,y,.83,.06,.06,1.42,wall);
  for(let z of [.83,1.57,2.25])box(.28,4.5,z,.06,2.36,.055,wall);
  box(.24,4.44,.76,.27,2.48,.1,wall);
  // Wall print and thin mount
  box(6.11,.25,.85,1.96,.07,1.46,steel);
  box(6.15,.33,.89,1.88,.02,1.38,['white','#fff','white']);
  out+='<g transform="translate('+pt(6.25,.36,2.17)+') skewY(26.565)"><rect width="59" height="42" fill="#ffead2"/><circle cx="40" cy="12" r="8" fill="#ff8546"/><path d="M0 25L16 10L45 42H0" fill="#657fef"/><path d="M0 38L34 20L59 34V42H0" fill="#254584"/></g>';
  // Shelf with individual volumes
  shadow(.8,2.6,64,23);
  box(.34,1.18,0,.08,2.74,2.01,['#fddeab','#d59963','#956038']);
  const colors=['#4a70bf','#f5e1b5','#df7845','#274371','#aabed3','#769f91'];
  for(let z of [0,.62,1.24,1.86]){
    box(.32,1.18,z,.72,2.74,.1,birch);
    if(z<1.85) for(let j=0;j<13;j++){
      if(j===8 || (z===0 && j<4)) continue;
      let y=1.35+j*.18,d=.31+((j*7+Math.round(z*10))%5)*.043;
      box(.49,y,z+.1,.49,.159,d,['#f9efd6','#6d6774',colors[(j+Math.round(z*10))%6]]);
      line([.99,y+.023,z+.18],[.99,y+.136,z+.18],'#eef2ee',1.1);
    }
  }
  box(.32,3.86,0,.72,.095,1.96,birch);
  box(.32,1.17,0,.72,.095,1.96,birch);
// View cones are hypotheses. The robots need not have been here together.
  for(const [a,b,c,color] of [[[2.35,7.44],[2.67,1.95],[7.95,4.87],blue],[[7.95,2.7],[5.3,7.6],[2.02,2.6],orange]]){
    poly([a,b,c],color,'opacity=".12"');
    for(let end of [b,c])line(a,end,color,1.2,'opacity=".7" stroke-dasharray="6 4"');
  }
  function trail(color,path) {
    out+='<path d="'+path+'" stroke="'+color+'" stroke-width="2.6" stroke-dasharray="6 7" stroke-linecap="round" fill="none"/>';
  }
  trail(blue,'M130 343Q75 317 115 289T202 278');
  trail(orange,'M644 336Q696 307 653 281L564 303');
  // Individual objects, including a task lamp, wooden crate and a broad-leaf plant
  const leaf=(x,y)=> {
    shadow(x,y,31,14);
    let [u,v]=p(x,y);
    out+=`<g transform="translate(${u} ${v})">
      <path d="M-23 -29L-16 0Q0 14 16 0L23 -29Z" fill="url(#pot)"/>
      <ellipse cy="-29" rx="23" ry="11" fill="#fdba80"/>
      <ellipse cy="-29" rx="19" ry="8" fill="#754631"/>`;
    for(let [a,l,w,c] of [[-32,72,13,'#27806e'],[27,67,13,'#2c876d'],[-8,84,12,'#43a688'],[-65,53,11,'#369578'],[58,55,14,'#41ab85'],[-35,44,12,'#65bb88'],[15,48,13,'#5eb582'],[78,35,10,'#37806b']]){
      out+=`<g transform="translate(0 -29) rotate(${a})"><path d="M0 0 Q-2 -12 0 ${-l*.3} Q${-w*2} ${-l*.7} 0 ${-l} Q${w*2} ${-l*.7} 0 ${-l*.3}" fill="${c}" stroke="#257764" stroke-width="1"/><path d="M0 0 Q-2 -25 0 ${-l*.91}" stroke="#165548" fill="none" stroke-opacity=".45" stroke-width="1.5"/></g>`;
    }
    out+='</g>';
  };
  const lamp=[5.62,2.8],plant=[3.04,4.63],crate=[5.25,5.04];
  shadow(...lamp,27,10);
  tube(...lamp,.02,16,5,'#405171','#7b8faf');
  tube(...lamp,.15,3.8,66,'#506487','#333f65');
  out+=`<g transform="translate(${pt(...lamp,1.95)})"><path d="M-30 4L-17 -31Q0 -43 17 -31L30 4Q0 22 -30 4" fill="url(#shade)"/><ellipse cy="4" rx="30" ry="11" fill="#ffe59d"/><ellipse cy="-31" rx="17" ry="6" fill="#ffefc6"/><ellipse cy="3" rx="17" ry="6" fill="#fffbce"/></g>`;
  leaf(...plant);
  shadow(...crate,66,21);
  box(4.41,4.4,.01,1.68,1.28,.97,['#96613c','#99532c','#8d4a2d']);
  for(let i=0;i<4;i++)box(4.39,4.37+i*.336,.98,1.72,.31,.06,birch);
  for(let i=0;i<3;i++){
    box(4.39,5.67,.08+i*.295,1.72,.055,.26,birch);
    box(6.09,4.37,.08+i*.295,.06,1.35,.26,birch);
  }
  for(const x of [4.42,5.96])box(x,5.73,0,.12,.038,1.035,birch);
  for(const y of [4.42,5.52])box(6.14,y,0,.04,.12,1.035,birch);
  box(5.03,5.74,.68,.44,.03,.106,steel);
// Three axles, twin optical sensors and an elevated range scanner.
  function robot(x,y,tint,palette,flip) {
    shadow(x,y,58,22);
    const [u,v]=p(x,y);
    heading=-.36;
    out+=`<g transform="translate(${u} ${v}) scale(${flip?-1:1} 1) translate(-380 -117)">`;
    // Each sidewall lies in the chassis X/Z plane. Sweep the tread
    // along the axle (Y), then draw the nearer rim over it.
    function wheel(wx,wy) {
      const r=.302, width=.243;
      const [x0,y0]=p(1,0), xx=x0-380, xy=y0-117;
      for (let n=0;n<=8;n++){
        const [a,b]=p(wx,wy-width+n*width/8,r);
        out+=`<g transform="matrix(${xx/36} ${xy/36} 0 1 ${a} ${b})">
          <circle r="${r*36}" fill="${n===8?'url(#tyre)':n%2?'#314059':'#25344c'}" stroke="#1b2b44" stroke-width=".75"/>`;
        if(n===8) out+='<circle r="6.9" fill="#b9c9de"/><circle r="4.4" fill="#354565"/><circle r="2.2" fill="#edf4ff"/>';
        out+='</g>';
      }
    }
    for(let i=-1;i<2;i++)wheel(i*.69,-.47);
    box(-1,-.54,.32,2,1.08,.24,steel);
    box(-.97,-.57,.54,1.94,1.14,.21,palette);
    box(-.89,-.5,.75,1.76,1,.08,['#f9fcff','#d6e0ef','#a9b5cf']);
    box(-1.06,-.53,.39,.09,1.06,.1,wall);
    for(let i=-1;i<2;i++)wheel(i*.69,.47+.243);
    box(-.72,-.34,.83,.66,.68,.15,steel);
    tube(-.38,0,.98,15,7,'#233047','#d8e3f3');
    tube(-.38,0,1.16,12,4,tint,'white');
    box(.32,-.13,.83,.19,.26,.26,steel);
    box(.26,-.43,1.07,.42,.86,.27,['#899bb9','#3a4966','#15213b']);
    for(let cy of [-.26,0,.26])disk(.69,cy,1.2,3,3.8,'#93cced');
    heading=0;
    out+='</g>';
  }
  robot(2.35,7.44,blue,['#769bff',blue,'#1735a7'],false);
  robot(7.95,2.7,orange,['#ffc294',orange,'#bf4726'],true);
  const marks=[[...plant,2.65],[...lamp,2.28],[...crate,1.45]];
  for(let i=0;i<3;i++){
    line(marks[i],marks[(i+1)%3],'#354360',1.8,'stroke-dasharray="4 5"');
    disk(...marks[i],6.3,6.3,'#222e4c','stroke="white" stroke-width="3"');
  }
  for(const [x,y,text,c] of [[207,355,'Rover A',blue],[564,373,'Rover B',orange]]){
    out+=`<g transform="translate(${x} ${y})"><rect x="-52" y="-19" width="104" height="34" rx="17" fill="${c}"/><text y="4" text-anchor="middle" fill="white" font-size="17" font-weight="650">${text}</text></g>`;
  }
  host.innerHTML=out;
}
drawStudio(document.getElementById('studio'));
