"use strict";

(() => {
  const tones = ["#5ad7ce", "#b59afe", "#ffbc69", "#ff8693"];
  const ink = "#0b111a";
  const lime = "#dfff36";
  const tint = i => tones[i] || "#cedbea";
  const valid = p => p && Number.isFinite(p[0]) && Number.isFinite(p[1]) && Number.isFinite(p[2]);
  const clamp = (v, min, max) => Math.min(max, Math.max(min, v));

  // Orthographic: +z up, and +x right / +y up in the top view. The third
  // coordinate points towards the observer, for per-pixel depth testing.
  function basis(yaw, pitch) {
    const c = Math.cos(yaw), s = Math.sin(yaw);
    const u = Math.sin(pitch), v = Math.cos(pitch);
    return p => {
      const along = c*p[1] - s*p[0];
      return [c*p[0] + s*p[1], u*along + v*p[2], u*p[2] - v*along];
    };
  }

  function spacing(target) {
    const power = 10 ** Math.floor(Math.log10(target));
    return power * (target / power >= 5 ? 5 : target / power >= 2 ? 2 : 1);
  }

  function extent(lo,hi,rotate) {
    const dims = hi.map((v,i) => v-lo[i]);
    const axes = [rotate([dims[0],0,0]),rotate([0,dims[1],0]),rotate([0,0,dims[2]])];
    return [0,1].map(i => Math.max(.5,axes.reduce((a,v) => a+Math.abs(v[i]),0)));
  }

  // Draw only the visible side of each surface. ImageData avoids a separate
  // Canvas style change and path for every RGB sample on every drag event.
  function raster(image, depth, points, project, mode, radius, ratio) {
    const { width, height, data } = image;
    data.fill(0);
    depth.fill(-Infinity);
    const palette = tones.map(hex => [1,3,5].map(i => parseInt(hex.slice(i,i+2),16)));
    const r = Math.round(radius*ratio);
    const spans = [];
    for (let dy = -r; dy <= r; ++dy)
      spans.push(Math.round(Math.sqrt(r*r - dy*dy)));
    for (const p of points) {
      if (!valid(p)) continue;
      const [x,y,z] = project(p);
      const cx = Math.round(x*ratio), cy = Math.round(y*ratio);
      if (cx < -r || cy < -r || cx >= width+r || cy >= height+r) continue;
      const rgb = mode === "rover" && palette[p[3]];
      const red = rgb ? rgb[0] : p[4], green = rgb ? rgb[1] : p[5], blue = rgb ? rgb[2] : p[6];
      for (let j = Math.max(0,cy-r); j <= Math.min(height-1,cy+r); ++j) {
        const half = spans[j-cy+r];
        const max = j*width + Math.min(width-1,cx+half);
        for (let k = j*width+Math.max(0,cx-half); k <= max; ++k) {
          if (depth[k] >= z) continue;
          depth[k] = z;
          data[4*k] = red; data[4*k+1] = green; data[4*k+2] = blue; data[4*k+3] = 255;
        }
      }
    }
  }

  function grid(ctx, project, lo, hi, step, width, height) {
    ctx.globalCompositeOperation = "destination-over";
    ctx.beginPath();
    for (let axis = 0; axis < 2; ++axis) {
      const start = Math.floor(lo[axis]/step)-1, end = Math.ceil(hi[axis]/step)+1;
      const across = 1-axis;
      const point = [0,0,lo[2]];
      // Bound the stroke count for deep zoom.
      const stride = Math.max(1, Math.ceil((end-start)/100));
      for (let i = start; i <= end; i+=stride) {
        point[axis] = i*step;
        point[across] = (Math.floor(lo[across]/step)-1)*step;
        const [x,y] = project(point);
        point[across] = (Math.ceil(hi[across]/step)+1)*step;
        const [x2,y2] = project(point);
        ctx.moveTo(x,y); ctx.lineTo(x2,y2);
      }
    }
    ctx.strokeStyle = "#1c2b40"; ctx.lineWidth = 1; ctx.stroke();
    ctx.fillStyle = ink; ctx.fillRect(0,0,width,height);
    ctx.globalCompositeOperation = "source-over";
  }

  function links(ctx, project, paths, edges) {
    ctx.lineJoin = ctx.lineCap = "round";
    for (const path of paths) {
      ctx.beginPath();
      let active = false;
      for (const p of path.points || []) {
        if (!valid(p)) { active = false; continue; }
        const [x,y] = project(p);
        if (active) ctx.lineTo(x,y);
        else ctx.moveTo(x,y);
        active = true;
      }
      ctx.strokeStyle = "#08101edb"; ctx.lineWidth = 5; ctx.stroke();
      ctx.strokeStyle = tint(path.index); ctx.lineWidth = 2.4; ctx.stroke();
    }
    for (const selected of [false,true]) {
      ctx.beginPath();
      for (const e of edges) {
        if (!!e.selected !== selected || !valid(e.a) || !valid(e.b)) continue;
        const [x,y] = project(e.a), [x2,y2] = project(e.b);
        ctx.moveTo(x,y); ctx.lineTo(x2,y2);
      }
      if (selected) {
        ctx.lineWidth = 4; ctx.strokeStyle = "#09101aaa"; ctx.stroke();
        ctx.setLineDash([5,4]);
      }
      ctx.lineWidth = selected ? 2 : 1;
      ctx.strokeStyle = selected ? "#ffda84" : "#c3d4f54d";
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  function cameras(ctx, project, rotate, selected, width, height) {
    const markers = selected.filter(c => valid(c.position)).map(c => {
      const [x,y] = project(c.position);
      return { x,y, camera:c, color:tint(c.index) };
    }).filter(m => m.x >= 0 && m.x <= width && m.y >= 0 && m.y <= height);
    for (const {x,y,camera,color} of markers) {
      if (valid(camera.forward)) {
        const [u,v,w] = rotate(camera.forward);
        const length = Math.hypot(u,v,w);
        const foreshortening = length && Math.hypot(u,v)/length;
        if (foreshortening > .08) {
          const angle = Math.atan2(-v,u);
          ctx.beginPath(); ctx.moveTo(x,y);
          ctx.arc(x,y,42*foreshortening,angle-.38,angle+.38);
          ctx.closePath(); ctx.fillStyle = color+"50"; ctx.fill();
          ctx.strokeStyle = color; ctx.lineWidth = 1.4; ctx.stroke();
          ctx.beginPath(); ctx.moveTo(x,y); ctx.lineTo(x+42*u/length,y-42*v/length); ctx.stroke();
        }
      }
      ctx.beginPath(); ctx.arc(x,y,6,0,2*Math.PI);
      ctx.fillStyle = color; ctx.fill();
      ctx.strokeStyle = ink; ctx.lineWidth = 2; ctx.stroke();
    }

    // Two cameras often coincide at a good alignment. Keep their labels
    // separate and draw a short leader to the actual position of each.
    const labels = [];
    ctx.font = "600 12px system-ui, sans-serif"; ctx.textBaseline = "middle";
    for (const {x,y,camera,color} of markers) {
      const text = camera.label || String(camera.index+1);
      const size = Math.min(width-14,ctx.measureText(text).width+14);
      const left = clamp(x+size+20 <= width ? x+13 : x-13-size,6,width-size-6);
      const options = [-30,30,-56,56,0].map(dy => clamp(y+dy,17,height-17));
      const mid = options.find(m =>
        labels.every(l => Math.abs(m-l.mid) >= 24 || left > l.end || left+size < l.start) &&
        markers.every(n => Math.abs(m-n.y)>16 || left>n.x+7 || left+size<n.x-7)) ?? options[0];
      labels.push({mid,start:left,end:left+size});
      ctx.beginPath(); ctx.moveTo(x,y); ctx.lineTo(clamp(x,left,left+size),mid);
      ctx.lineWidth = 1; ctx.strokeStyle = color; ctx.stroke();
      ctx.fillStyle = "#09101df0"; ctx.fillRect(left,mid-11,size,22);
      ctx.fillStyle = color; ctx.fillText(text,left+7,mid,size-14);
    }
    return labels.concat(markers.map(({x,y})=>({mid:y,start:x-6,end:x+6})));
  }

  // Edges and small pins stay on the measured centres. Offset the selectable
  // badges in screen space: matching surfaces often project to the same pixel.
  function placeBadges(nodes, width, height, obstacles) {
    const placed = [], pins = [...nodes.values()];
    for (const n of pins) {
      const direction = n.side ? 1 : -1;
      const free = (x,y) =>
        !placed.some(p => (p.x-x)**2+(p.y-y)**2 < 40**2) &&
        !obstacles.some(p => x>p.start-20 && x<p.end+20 && Math.abs(y-p.mid)<31);
      let candidate;
      search: for (let radius=32;radius<200;radius+=21) {
        for (const k of [-2,2,0,-1,1,-3,3,-4,4,-5,5,-6,6,-7,7,8]) {
          const x = clamp(n.px+direction*radius*Math.cos(k*Math.PI/8),20,width-20);
          const y = clamp(n.py+radius*Math.sin(k*Math.PI/8),20,height-20);
          if (!free(x,y)) continue;
          if (!candidate) candidate = {x,y};
          if (pins.some(p => (p.px-x)**2+(p.py-y)**2 < 22**2)) continue;
          candidate = {x,y};
          break search;
        }
      }
      if (!candidate) continue;
      Object.assign(n,candidate);
      placed.push(n);
    }
    return placed;
  }

  // Convex envelope of the actual samples in this projection, not a box
  // inferred from a semantic category. Use the same polygon for hover and drawing.
  function hull(xy) {
    xy = [...xy].sort((a,b)=>a[0]-b[0] || a[1]-b[1]);
    if (xy.length<3) return xy;
    const cross = (a,b,c) => (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0]);
    const half = points => {
      const chain = [];
      for (const p of points) {
        while (chain.length>=2 && cross(chain.at(-2),chain.at(-1),p)<=0) chain.pop();
        chain.push(p);
      }
      chain.pop();
      return chain;
    };
    return half(xy).concat(half(xy.reverse()));
  }

  // Prefer a nearby sample over empty space inside a convex envelope, then
  // the front surface. Break near-depth ties in favour of the smaller object.
  function pickSurface(nodes,x,y) {
    const candidates = [];
    for (const n of nodes) {
      if (!n.samples.length) continue;
      let distance = Infinity, z = -Infinity;
      for (const p of n.samples) {
        const d = (p[0]-x)**2 + (p[1]-y)**2;
        if (d<distance || (d===distance && p[2]>z)) {
          distance = d;
          z = p[2];
        }
      }
      const near = distance<=9**2;
      let inside = n.path.length>=3, area = 0;
      for (let i=0;i<n.path.length;i++) {
        const a = n.path[i], b = n.path[(i+1)%n.path.length];
        if ((b[0]-a[0])*(y-a[1]) < (b[1]-a[1])*(x-a[0])) inside=false;
        area += a[0]*b[1]-b[0]*a[1];
      }
      if (near || inside) candidates.push({key:n.key,distance,z,near,area:Math.abs(area)});
    }
    if (!candidates.length) return null;
    const direct = candidates.filter(c=>c.near);
    const pool = direct.length ? direct : candidates;
    const front = Math.max(...pool.map(c=>c.z));
    const visible = pool.filter(c=>c.z>=front-.03);
    return visible.sort((a,b)=>a.area-b.area || a.distance-b.distance)[0].key;
  }

  function outlines(ctx, nodes, focus) {
    // Alternate the second outline so that even coincident hulls expose both
    // agents' support. The pair hue stays the same on both sides.
    for (const side of [0,1]) {
      for (const n of nodes) {
        if (n.side!==side || !focus.has(n.key) || !n.path.length) continue;
        const path = n.path;
        ctx.beginPath();
        if (path.length===1) ctx.arc(path[0][0],path[0][1],2,0,Math.PI*2);
        else {
          ctx.moveTo(path[0][0],path[0][1]);
          for (let i=1;i<path.length;i++) ctx.lineTo(path[i][0],path[i][1]);
          ctx.closePath();
        }
        ctx.globalAlpha = .15; ctx.fillStyle = n.color; ctx.fill(); ctx.globalAlpha = 1;
        if (side) ctx.setLineDash([9,5]);
        ctx.strokeStyle = "#040917be"; ctx.lineWidth = 5; ctx.stroke();
        ctx.strokeStyle = n.color; ctx.lineWidth = side ? 3.5 : 2; ctx.stroke();
        ctx.setLineDash([]);
      }
    }
  }

  function drawGraph(ctx, project, graph, hovered, width, height, obstacles) {
    const nodes = new Map(), focus = new Set(), surfaces = [];
    for (const node of graph.nodes) {
      if (!valid(node.position)) continue;
      const [px,py] = project(node.position);
      const samples = (node.points || []).filter(valid).map(project);
      const projected = {...node,px,py,samples,path:hull(samples)};
      surfaces.push(projected);
      if (node.local || px<0 || px>width || py<0 || py>height) continue;
      nodes.set(node.key,projected);
    }
    const hits = placeBadges(nodes,width,height,obstacles);
    const key = hovered ?? graph.hovered ?? graph.selected;
    if (key != null) {
      focus.add(key);
      for (const e of graph.edges) {
        if (e.kind==="match" && (e.a===key || e.b===key)) {
          focus.add(e.a); focus.add(e.b);
        }
      }
      // Other pieces of the focused local group get outlines, never
      // additional graph edges or independent correspondence badges.
      if(graph.companions?.size){
        const group=graph.companions;
        outlines(ctx,surfaces.filter(n=>group.has(n.key)).map(n=>({...n,color:group.get(n.key)})),group);
      }else outlines(ctx,surfaces,focus);
    }
    const line = (x,y,u,v,color,size) => {
      ctx.beginPath(); ctx.moveTo(x,y); ctx.lineTo(u,v);
      ctx.lineWidth = size; ctx.strokeStyle = color; ctx.stroke();
    };
    // Keep actual metric edges distinct from the cross-agent associations
    // between badges. Draw the selected neighbourhood above the other links.
    for (const active of [false,true]) {
      for (const e of graph.edges) {
        if ((focus.has(e.a)||focus.has(e.b))!==active) continue;
        const a = nodes.get(e.a), b = nodes.get(e.b);
        if (!a || !b || e.kind!=="spatial") continue;
        const weight = clamp(e.weight ?? 1,0,1);
        ctx.globalAlpha = active ? .5+weight*.5 : focus.size ? .07 : .12+.42*weight;
        const size = active ? 2.2 : 1.2;
        const color = a.side ? "#d9c5ff" : "#8df5e9";
        line(a.px,a.py,b.px,b.py,color,size);
      }
    }
    for (const n of hits) {
      ctx.globalAlpha = focus.size && !focus.has(n.key) ? .35 : .95;
      line(n.px,n.py,n.x,n.y,ink,3);
      line(n.px,n.py,n.x,n.y,n.color,1.3);
      ctx.beginPath(); ctx.arc(n.px,n.py,3,0,Math.PI*2);
      ctx.fillStyle = n.color; ctx.fill();
      ctx.strokeStyle=ink; ctx.lineWidth=1; ctx.stroke();
    }
    for (const e of graph.edges) {
      if (e.kind!=="match") continue;
      const a = nodes.get(e.a), b = nodes.get(e.b);
      if (a?.x==null || b?.x==null) continue;
      const active = focus.has(e.a);
      ctx.globalAlpha = active ? 1 : focus.size ? .27 : .9;
      ctx.setLineDash([4,4]);
      line(a.x,a.y,b.x,b.y,ink,4);
      line(a.x,a.y,b.x,b.y,a.color,active ? 2.7 : 1.8);
      ctx.setLineDash([]);
    }
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.font = "700 11px system-ui, sans-serif";
    for (const {key,side,label,x,y,color,extra,zero} of hits) {
      const active = focus.has(key);
      ctx.globalAlpha = focus.size && !active ? .72 : 1;
      ctx.beginPath();
      if (side) {
        ctx.moveTo(x,y-17); ctx.lineTo(x+17,y); ctx.lineTo(x,y+17);
        ctx.lineTo(x-17,y); ctx.closePath();
      } else ctx.arc(x,y,13,0,Math.PI*2);
      ctx.strokeStyle=ink; ctx.lineWidth=5; ctx.stroke();
      ctx.fillStyle=active ? color : ink; ctx.fill();
      if(zero)ctx.setLineDash([3,3]);
      ctx.strokeStyle=active ? "#fff" : color; ctx.lineWidth=2; ctx.stroke();
      if(zero)ctx.setLineDash([]);
      ctx.fillStyle=active ? ink : "#fff";
      ctx.fillText(label,x,y,21);
      if(extra){
        ctx.beginPath();ctx.arc(x+11,y-11,6,0,Math.PI*2);ctx.fillStyle=color;ctx.fill();
        ctx.strokeStyle=ink;ctx.lineWidth=1.5;ctx.stroke();
        ctx.fillStyle=ink;ctx.fillText("+",x+11,y-10.5);
      }
    }
    ctx.globalAlpha=1;
    ctx.textAlign="start";
    return surfaces;
  }

  // The combined points are authoritative. A group's colour can annotate
  // those samples, but cannot add geometry or change the focus bounds.
  function queryColors(points, groups) {
    if (!Array.isArray(groups) || !groups.length) return null;
    const key = p => p[0]+","+p[1]+","+p[2];
    const colors = new Map(points.map(p=>[key(p),new Set()]));
    let grouped = false;
    for (const g of groups) {
      if (!Array.isArray(g?.points) || typeof g.color!=="string" ||
          !/^#(?:[\da-f]{3,4}|[\da-f]{6}|[\da-f]{8})$/i.test(g.color)) continue;
      for (const p of g.points) {
        if (!valid(p)) continue;
        const set = colors.get(key(p));
        if (!set) continue;
        set.add(g.color);
        grouped = true;
      }
    }
    return grouped ? points.map(p=>colors.get(key(p))) : null;
  }

  // Keep the front sample per colour at each pixel. Where agents coincide,
  // split the dot instead of hiding one agent under another. Batch by colour.
  function groupDiscs(ctx, cells, radius) {
    const layers = new Map();
    for (const cell of cells.values()) {
      let start = 0;
      const step = Math.PI*2/cell.size;
      for (const [color,[x,y]] of cell) {
        if (!layers.has(color)) layers.set(color,[]);
        layers.get(color).push([x,y,start,start+step]);
        start += step;
      }
    }
    for (const [color,arcs] of layers) {
      ctx.beginPath();
      for (const [x,y,start,end] of arcs) {
        ctx.moveTo(x,y);
        ctx.arc(x,y,radius,start,end);
        ctx.closePath();
      }
      ctx.fillStyle = color;
      ctx.fill();
    }
  }

  // Query support is a separate overlay, not a graph node or a match. Draw
  // the outline of the sample discs without connecting gaps between patches.
  function querySurface(ctx, project, query, w, h, obstacles) {
    const visible = [], cells = query.colors && new Map();
    let minX = w, maxX = 0, top = h, bottom = 0;
    query.points.forEach((point,i)=>{
      const p = project(point), [x,y,z] = p;
      if (x<0 || x>w || y<0 || y>h) return;
      visible.push(p);
      minX = Math.min(minX,x); maxX = Math.max(maxX,x);
      top = Math.min(top,y); bottom = Math.max(bottom,y);
      if (!cells) return;
      const key = Math.round(y)*(Math.ceil(w)+1)+Math.round(x);
      if (!cells.has(key)) cells.set(key,new Map());
      const cell = cells.get(key), colors = query.colors[i];
      for (const color of colors.size ? colors : [lime]) {
        if (!cell.has(color) || z>cell.get(color)[2]) cell.set(color,p);
      }
    });
    if (!visible.length) return null;
    const discs = (radius,color) => {
      ctx.beginPath();
      for (const [x,y] of visible) {
        ctx.moveTo(x+radius,y);
        ctx.arc(x,y,radius,0,Math.PI*2);
      }
      ctx.fillStyle = color;
      ctx.fill();
    };
    // Dense team observations need smaller dots so that interleaved surfaces
    // stay distinguishable. Use projected spacing, not a scene-wide radius.
    const area = Math.max(8,maxX-minX)*Math.max(8,bottom-top);
    const radius = cells ? clamp(.6*Math.sqrt(area/cells.size),1.25,3.5) : 3.5;
    discs(radius+1.5,ink);
    if (cells) groupDiscs(ctx,cells,radius);
    else {
      discs(3.5,lime);
      discs(1.6,"#fbffc7");
    }

    // Pin a real sample, even for a sparse part or a clipped projection.
    const [u,v] = project(query.anchor);
    const distance = p => (p[0]-u)**2+(p[1]-v)**2;
    const [x,y] = visible.reduce((a,b)=>distance(a)<=distance(b)?a:b);
    const font = "750 14px system-ui, sans-serif";
    ctx.font = font;
    const width = Math.min(w-12,ctx.measureText(query.label).width+24);
    const left = clamp(x-width/2,6,w-width-6);
    const options = [top-32,bottom+32,y-52,y+52].map(m=>clamp(m,20,h-20));
    const mid = options.find(m=>Math.abs(y-m)>28 &&
      obstacles.every(o=>left>o.end+4 || left+width<o.start-4 || Math.abs(o.mid-m)>30))
      ?? options.find(m=>Math.abs(y-m)>28) ?? options[0];
    obstacles.push({mid,start:left,end:left+width},{mid:y,start:x-10,end:x+10});

    // Reserve room first; paint the pin and callout last, above graph badges.
    return () => {
      ctx.beginPath();
      ctx.moveTo(x,y+Math.sign(mid-y)*9);
      ctx.lineTo(clamp(x,left+8,left+width-8),mid);
      ctx.strokeStyle = ink; ctx.lineWidth = 5; ctx.stroke();
      ctx.strokeStyle = lime; ctx.lineWidth = 2; ctx.stroke();
      ctx.beginPath(); ctx.arc(x,y,9,0,Math.PI*2);
      ctx.strokeStyle = ink; ctx.lineWidth = 6; ctx.stroke();
      ctx.strokeStyle = lime; ctx.lineWidth = 3; ctx.stroke();
      ctx.fillStyle = ink; ctx.fillRect(left-2,mid-16,width+4,32);
      ctx.fillStyle = lime; ctx.fillRect(left,mid-14,width,28);
      ctx.font = font; ctx.textBaseline = "middle"; ctx.fillStyle = ink;
      ctx.fillText(query.label,left+10,mid,width-20);
    };
  }

  class InspectionCloud {
    constructor(canvas) {
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d");
      this.yaw = -.32;
      this.pitch = .86;
      this.mode = "rgb";
      this.frame = null;
      this.overlay = null;
      this.showGraph = true;
      this.showTrails = true;
      this.query = null;
      this.hoverKey = null;
      this.setData({});
      this.style = {cursor:canvas.style.cursor, touchAction:canvas.style.touchAction};
      Object.assign(canvas.style,{cursor:"grab",touchAction:"none"});
      const release = (e,click=false) => {
        const drag = this.drag;
        if (!drag || e.pointerId !== drag.id) return;
        this.drag = null;
        canvas.style.cursor = "grab";
        const graph = this.showGraph && this.overlay;
        if (!click || !graph || graph !== drag.overlay || drag.moved || drag.pan) return;
        if (Math.hypot(e.clientX-drag.x,e.clientY-drag.y) >= 4) return;
        const key = this.hit(e);
        if (key!=null && e.pointerType!=="touch") canvas.style.cursor = "pointer";
        if (key === drag.key) graph.onSelect?.(key === graph.selected ? null : key);
      };
      this.handlers = {
        pointerdown:e => {
          if (e.button !== 0 || this.drag) return;
          canvas.setPointerCapture(e.pointerId);
          this.drag = {id:e.pointerId,x:e.clientX,y:e.clientY,pan:e.shiftKey,
            overlay:this.showGraph && this.graphHits.length ? this.overlay : null,
            key:this.hit(e),moved:false};
          canvas.style.cursor = "grabbing";
        },
        pointermove:e => {
          if (!this.drag) {
            if (e.pointerType!=="touch") this.hover(this.hit(e));
            return;
          }
          if (e.pointerId !== this.drag.id) return;
          const dx = e.clientX-this.drag.x, dy = e.clientY-this.drag.y;
          if (this.drag.overlay && !this.drag.moved && Math.hypot(dx,dy)<4) return;
          this.hover(null);
          this.drag.moved = true;
          this.drag.x = e.clientX; this.drag.y = e.clientY;
          if (this.drag.pan) { this.panX+=dx; this.panY+=dy; }
          else {
            this.yaw -= dx*.008;
            this.pitch = clamp(this.pitch+dy*.008,.06,Math.PI/2);
          }
          this.request();
        },
        pointerleave:()=>this.hover(null),
        pointerup:e=>release(e,true), pointercancel:release, lostpointercapture:release,
        wheel:e => {
          e.preventDefault();
          const rect = canvas.getBoundingClientRect();
          const delta = e.deltaY*(e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? rect.height : 1);
          const next = clamp(this.zoom*Math.exp(-delta*.0018),.2,32);
          const anchor = 1-next/this.zoom;
          this.panX += anchor*(e.clientX-rect.left-rect.width/2-this.panX);
          this.panY += anchor*(e.clientY-rect.top-rect.height/2-this.panY);
          this.zoom = next;
          this.request();
        }
      };
      for (const [type,fn] of Object.entries(this.handlers))
        canvas.addEventListener(type,fn,{passive:false});
      this.resize = () => this.request();
      this.observer = new ResizeObserver(this.resize);
      this.observer.observe(canvas);
      window.addEventListener("resize",this.resize);
    }

    setData({points=[],paths=[],cameras=[],edges=[]}) {
      this.data = {points,paths,cameras,edges};
      this.graphHits = [];
      // Stay at the current orbit when stepping through captures.
      if (!this.center) this.fit();
      else this.request();
    }
    graph(overlay) {
      this.overlay = overlay;
      if (!overlay) this.graphHits = [];
      if (!overlay?.nodes.some(n => n.key===this.hoverKey)) this.hoverKey = null;
      if (this.showGraph && !this.center && overlay) this.fit();
      else this.request(false);
    }
    graphVisible(visible) {
      if (this.showGraph === !!visible) return;
      this.showGraph = !!visible;
      // Retain the current model (including externally selected parts), but
      // never let a click span visibility changes. Orbit/pan may continue.
      this.graphHits = [];
      if (this.drag) this.drag.overlay = this.drag.key = null;
      if (!this.showGraph) this.hover(null);
      if (this.showGraph && !this.center && this.overlay) this.fit();
      else this.request(false);
    }
    trailsVisible(visible) {
      if (this.showTrails === !!visible) return;
      this.showTrails = !!visible;
      this.request(false);
    }
    highlight(result) {
      const xyz = p => [p[0],p[1],p[2]];
      const points = Array.isArray(result?.points) ? result.points.filter(valid).map(xyz) : [];
      this.query = null;
      if (points.length) {
        const lo = points[0].slice(), hi = lo.slice();
        for (const p of points) {
          for (let i=0;i<3;i++) {
            lo[i] = Math.min(lo[i],p[i]);
            hi[i] = Math.max(hi[i],p[i]);
          }
        }
        const center = lo.map((v,i)=>(v+hi[i])/2);
        const distance = p => (p[0]-center[0])**2+(p[1]-center[1])**2+(p[2]-center[2])**2;
        const anchor = points.reduce((a,b)=>distance(a)<=distance(b)?a:b);
        const label = typeof result.label==="string" && result.label.trim() || "Query";
        const forward = valid(result.forward) ? xyz(result.forward) : null;
        const colors = queryColors(points,result.groups);
        this.query = {points,label,forward,lo,hi,center,anchor,colors};
      }
      if (this.query && !this.center) this.fit();
      else this.request(false);
      return !!this.query;
    }
    focusHighlight() {
      if (!this.query) return false;
      const {forward,center} = this.query;
      if (forward) {
        const [x,y,z] = forward, horizontal = Math.hypot(x,y);
        if (horizontal>0) this.yaw = Math.atan2(-x,y);
        // Look along the query camera, with enough elevation for depth cues.
        this.pitch = clamp(Math.atan2(-z,horizontal),.32,Math.PI/2);
      }
      this.fit();
      this.center = center;
      const rotate = basis(this.yaw,this.pitch);
      // Frame the actual projected samples: a rotated world-space bounding
      // box can be much larger than the chair or tabletop inside it.
      const target = [.9,.9];
      const origin = rotate(center);
      for (const point of this.query.points) {
        const p = rotate(point);
        for (let i=0;i<2;i++) target[i] = Math.max(target[i],2.65*Math.abs(p[i]-origin[i]));
      }
      this.extent = extent(this.lo,this.hi,rotate).map((v,i)=>Math.max(v,target[i]));
      const {width,height} = this.canvas.getBoundingClientRect();
      const scale = dims => Math.min(width/dims[0],height/dims[1]);
      if (width>0 && height>0) this.zoom = clamp(scale(target)/scale(this.extent),1,32);
      return true;
    }
    hover(key) {
      if (!this.showGraph) key = null;
      if (!this.drag) this.canvas.style.cursor = key == null ? "grab" : "pointer";
      if (key===this.hoverKey) return;
      this.hoverKey = key;
      this.request(false);
      this.overlay?.onHover?.(key);
    }
    hit(e) {
      if (!this.showGraph || !this.overlay || !this.graphHits.length) return null;
      const rect = this.canvas.getBoundingClientRect();
      const x = e.clientX-rect.left, y = e.clientY-rect.top;
      const badge = this.graphHits.find(n => Math.hypot(n.x-x,n.y-y)<=18);
      if (badge) return badge.key;
      const pins = this.graphHits.filter(n => !n.local && Math.hypot(n.px-x,n.py-y)<=6);
      return pins.length===1 ? pins[0].key : pickSurface(this.graphHits,x,y);
    }
    color(mode) { this.mode = mode; this.request(); }
    top() { this.yaw = 0; this.pitch = Math.PI/2; this.fit(); }
    // View the wall from the cameras' side. The world axes in the saved
    // local frames are unrelated to the directions the cameras are facing.
    facePair() {
      const direction = this.data.cameras.reduce(([x,y],c)=>[x+c.forward[0], y+c.forward[1]],[0,0]);
      this.yaw = Math.atan2(-direction[0],direction[1])+.18;
      this.pitch = .47;
      this.fit();
    }
    fit() {
      this.panX = this.panY = 0;
      this.zoom = 1;
      const lo = [Infinity,Infinity,Infinity], hi = [-Infinity,-Infinity,-Infinity];
      const include = p => {
        if (!valid(p)) return;
        for (let i=0; i<3; ++i) {
          lo[i] = Math.min(lo[i],p[i]);
          hi[i] = Math.max(hi[i],p[i]);
        }
      };
      const {points,paths,cameras,edges} = this.data;
      // Ignore isolated long-range samples for framing only; retain these
      // points in the cloud. Never crop the trajectory or camera markers.
      if (points.length>1000) {
        const samples=points.filter((_,i)=>i%Math.ceil(points.length/1000)===0);
        for(let i=0;i<3;i++){
          const axis=samples.map(p=>p[i]).sort((a,b)=>a-b);
          lo[i]=axis[Math.floor(axis.length*.015)];
          hi[i]=axis[Math.floor(axis.length*.985)];
        }
      } else points.forEach(include);
      for (const path of paths) path.points?.forEach(include);
      for (const c of cameras) include(c.position);
      for (const e of edges) { include(e.a); include(e.b); }
      for (const n of this.overlay?.nodes || []) include(n.position);
      if (this.query) { include(this.query.lo); include(this.query.hi); }
      this.lo = lo; this.hi = hi;
      this.center = valid(lo) ? lo.map((v,i) => (v+hi[i])/2) : null;
      this.extent = null;
      this.request();
    }

    request(cloudChanged=true) {
      // Hover and selection repaint the overlay on top of existing RGB-D pixels.
      if (cloudChanged) this.cloudDirty = true;
      if (this.ctx && this.frame === null) this.frame = window.requestAnimationFrame(() => {
        this.frame = null;
        this.draw();
      });
    }
    draw() {
      const {ctx,canvas,data,center} = this;
      const {width:w, height:h} = canvas.getBoundingClientRect();
      this.graphHits = [];
      if (w < 40 || h < 40) return;
      // Cap supersampling for fullscreen displays. Reuse both buffers on drag.
      const ratio = Math.min(window.devicePixelRatio || 1, 2, Math.sqrt(4000000/(w*h)));
      const width = Math.round(w*ratio), height = Math.round(h*ratio);
      if (this.image?.width !== width || this.image?.height !== height) {
        canvas.width = width; canvas.height = height;
        this.image = ctx.createImageData(width,height);
        this.depth = new Float32Array(width*height);
        this.cloudDirty = true;
      }
      ctx.setTransform(ratio,0,0,ratio,0,0);
      if (!center) {
        ctx.fillStyle = ink; ctx.fillRect(0,0,w,h);
        return;
      }
      const rotate = basis(this.yaw,this.pitch);
      // Keep the fitted scale fixed during orbit, but honor aspect-ratio changes.
      if (!this.extent) this.extent = extent(this.lo,this.hi,rotate);
      const scale = .87*this.zoom*Math.min(w/this.extent[0],h/this.extent[1]);
      const [x0,y0,z0] = rotate(center);
      const project = p => {
        const [x,y,z] = rotate(p);
        return [w/2 + this.panX + (x-x0)*scale, h/2 + this.panY - (y-y0)*scale, z-z0];
      };
      const radius = clamp(.4*Math.sqrt(w*h*this.zoom/Math.max(1,data.points.length)),1,3.2);
      if (this.cloudDirty) {
        raster(this.image,this.depth,data.points,project,this.mode,radius,ratio);
        this.cloudDirty = false;
      }
      ctx.putImageData(this.image,0,0);
      const step = spacing(Math.min(w/3,108)/scale);
      grid(ctx,project,this.lo,this.hi,step,w,h);
      const overlay = this.showGraph && this.overlay?.nodes.length ? this.overlay : null;
      if (overlay || this.query) {
        ctx.fillStyle = overlay ? (this.query ? "#0409178c" : "#04091770") : "#04091742";
        ctx.fillRect(0,0,w,h);
      }
      if (this.showTrails) links(ctx,project,data.paths,data.edges);
      const obstacles = cameras(ctx,project,rotate,data.cameras,w,h);

      const units = step < 1 ? Math.round(step*1000)/10+" cm" : step+" m";
      const end = 16 + step*scale;
      obstacles.push({mid:h-24,start:0,end:Math.max(end+10,80)});
      const callout = this.query && querySurface(ctx,project,this.query,w,h,obstacles);
      if (overlay) {
        // A whole-entity search may isolate a different agent from the pin.
        // Keep hover inspection, but don't outline the original segment too.
        const graph = this.query?.colors ? {...overlay,selected:null} : overlay;
        this.graphHits = drawGraph(ctx,project,graph,this.hoverKey,w,h,obstacles);
      }
      ctx.font = "12px system-ui, sans-serif"; ctx.textBaseline = "middle";
      ctx.fillStyle = "#0b111ad9"; ctx.fillRect(8,h-43,Math.max(end,ctx.measureText(units).width+16),35);
      ctx.fillStyle = ctx.strokeStyle = "#d1dfed"; ctx.lineWidth = 1.5;
      ctx.fillText(units,16,h-32);
      ctx.beginPath(); ctx.moveTo(16,h-20); ctx.lineTo(16,h-16);
      ctx.lineTo(end,h-16); ctx.lineTo(end,h-20); ctx.stroke();
      callout?.();
    }
    destroy() {
      if (this.frame !== null) window.cancelAnimationFrame(this.frame);
      this.observer.disconnect();
      window.removeEventListener("resize",this.resize);
      for (const [type,fn] of Object.entries(this.handlers)) this.canvas.removeEventListener(type,fn);
      if (this.drag && this.canvas.hasPointerCapture(this.drag.id)) this.canvas.releasePointerCapture(this.drag.id);
      Object.assign(this.canvas.style,this.style);
      this.graphHits = [];
      this.ctx = this.image = this.depth = this.data = this.overlay = this.drag = this.query = null;
    }
  }

  InspectionCloud.hull = hull;
  InspectionCloud.pickSurface = pickSurface;
  if (typeof window !== "undefined") window.InspectionCloud = InspectionCloud;
  if (typeof module !== "undefined") {
    module.exports = InspectionCloud;
    module.exports.InspectionCloud = InspectionCloud;
  }
})();
