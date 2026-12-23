"""Display-only entity projections. No ROS, learned models or mapping state.

The frozen frame contains only source-local owners. The caller supplies *current*
confirmed global memberships each time it renders, so an unlink never needs a
new camera frame. Never infer a global identity from colour or local numbers.
"""
import colorsys
from dataclasses import dataclass, replace
import hashlib
import math

import cv2
import numpy as np

from segment_overlay import dense_display_ids, mask_consensus_ids
from collab_shared_ids import MAX_VISIBLE_SHARED_IDS, SHARED_ID_PATTERN


MAX_PIXELS = 1920 * 1080
LOCAL_BGR = (158, 153, 133)
TENTATIVE_BGR = (118, 169, 195)
UNKNOWN_BGR = (107, 105, 103)
_OVERFLOW = '__unretained_mask_ownership__'


def projection_step(shape):
    h,w=shape
    step=max(1,math.ceil(math.sqrt((h*w)/MAX_PIXELS)))
    # A strided grid rounds each dimension up independently. Unusual shapes
    # can otherwise exceed the pixel limit despite the area-based estimate.
    while ((h+step-1)//step)*((w+step-1)//step)>MAX_PIXELS:step+=1
    return step


def _track_slots(ids):
    # Keep the physically measured floor and original mask tracks first.
    # Under overflow reserve one veto bit: silently dropping a competitor
    # would turn an ambiguous overlap into an apparently clean shared ID.
    unique=dict.fromkeys(i for i in ids if isinstance(i,str) and i.startswith(('mask:','floor:','wall:')))
    order=sorted(unique,key=lambda s:0 if s.startswith('floor:') else 3 if s.startswith('wall:') else 2 if s.startswith('mask:part:') else 1)
    if len(order)>32:order=[*order[:31],_OVERFLOW]
    return {eid:i for i,eid in enumerate(order)}


@dataclass(frozen=True, eq=False)
class SharedProjection:
    robot_id: str
    session_id: str
    stamp_ns: int
    received_monotonic: float
    bgr: np.ndarray
    # 0: untouched image; -1: observed, no identity; +slot: local identity;
    # -(slot+1): tentative LOCAL mask ownership, never confidently shared.
    owners: np.ndarray
    local_ids: tuple = ()  # For recorded (also non-numeric) IDs; slot starts at 1.
    mask_owners: object = None  # Optional bit set of source-local masks measured at each pixel.
    mask_ids: tuple = ()
    evidence_kind: str = 'live_capture'


def add_mask_tracks(frame, overlays, native_shape):
    """Keep measured mask-track support separate from legacy E ownership.

    Only the shared renderer may display a confirmed mask track; it does not
    transfer membership to a mixed E label underneath. Without a linked mask,
    retain the native label. With a linked mask, all masks covering the pixel
    must confirm its canonical ID, as must any confirmed native owner there.
    Otherwise the pixel is unassigned. Re-evaluate after every link or unlink.
    """
    if frame is None or not overlays: return frame
    step=projection_step(native_shape)
    slots=_track_slots(eid for eid,_ in overlays)
    raster=np.zeros(frame.owners.shape,_mask_dtype(len(slots)))
    for eid,mask in overlays:
        if not isinstance(eid,str) or not eid.startswith(('mask:','floor:','wall:')) or np.shape(mask)!=native_shape: continue
        evidence=mask[::step,::step]
        if evidence.shape!=raster.shape or evidence.dtype!=bool: continue
        slot=slots.get(eid,slots.get(_OVERFLOW))
        raster[evidence]|=1<<slot
    return _with_mask_bits(frame,raster,slots)


def _mask_dtype(count):
    # At most four bytes per pixel and at most one raster, even for 32 overlaps.
    return np.uint8 if count<=8 else np.uint16 if count<=16 else np.uint32


def _with_mask_bits(frame,raster,slots):
    if not slots or not raster.any():return frame
    frozen=np.frombuffer(raster.tobytes(),raster.dtype).reshape(raster.shape)
    return replace(frame,mask_owners=frozen,mask_ids=tuple(slots))


def _freeze(robot, session, stamp, receipt, bgr, owners, ids=()):
    # A bytes-backed snapshot cannot be made writable using setflags, and
    # the worker may recycle every one of its own mutable arrays immediately.
    def copy(array, dtype):
        value=np.asarray(array,dtype=dtype)
        return np.frombuffer(value.tobytes(),dtype=dtype).reshape(value.shape)
    return SharedProjection(str(robot),str(session),int(stamp),float(receipt),
                            copy(bgr,np.uint8),copy(owners,np.int32),tuple(ids))


def projection_from_node(node, robot, session, rgb_stamp, receipt, bgr):
    projection=getattr(node,'last_segment_projection_context',None)
    if not projection:return None
    ctx,header=projection
    t=header.stamp
    if int(t.sec)*10**9+int(t.nanosec)!=rgb_stamp or ctx is None:return None
    seeds=ctx.get('id_image')
    if not isinstance(seeds,np.ndarray) or seeds.ndim!=2 or seeds.shape!=bgr.shape[:2] or not seeds.size:return None
    # Preserve the original pixel grid up to 1080p. Larger sensors keep a
    # registered strided preview, never a second unbounded raster/mask bank.
    step=projection_step(seeds.shape)
    seeds=seeds[::step,::step]; bgr=bgr[::step,::step]
    masks=[m[::step,::step] if m is not None else None for m in ctx.get('masks',[])]
    valid_masks=[m for m in masks if m is not None and m.shape==seeds.shape]
    pref=lambda name: bool(node.get_parameter(name).value)
    def local_id(sid):
        if sid not in node.seg_w:return None
        eid=node.entity_memory.segment_entity.get(sid)
        return node._effective_entity_id(eid) if eid is not None else None
    def tentative(sid):
        return node.entity_memory.pending.get(int(sid),{}).get('reason')=='ambiguous_support'
    fill=pref('segment_overlay_fill_masks') and not pref('segment_overlay_raw_support')
    base=seeds
    if fill and 'decisions' not in ctx:
        base=dense_display_ids(seeds,valid_masks,max(1,int(node.stride)//(2*step)))
    unique,indices=np.unique(base,return_inverse=True)
    lut=[]
    for sid in unique:
        eid=local_id(int(sid)) if sid>0 else None
        lut.append(0 if sid<=0 else -1 if eid is None else -(eid+1) if tentative(sid) else eid)
    labels=np.asarray(lut,np.int32)[indices].reshape(seeds.shape)
    measured=labels
    covered=np.zeros(seeds.shape,bool)
    for m in valid_masks:covered|=np.asarray(m,bool)
    if fill and 'decisions' in ctx:
        dominant=pref('segment_overlay_dominant_owner')
        decisions=ctx.get('entity_display_decisions',[]) if dominant else ctx['decisions']
        if dominant:
            # A consensus on the entity does not make contested local segment
            # ownership certain. Keep these guessed pixels local even if linked.
            decisions=[dict(d,display_provisional=True) if any(tentative(s) for s in d.get('segments',[]))
                       else d for d in decisions]
        owners,uncertain=mask_consensus_ids(seeds.shape,masks,decisions,local_id,dominant)
        labels=owners.copy()
        labels[uncertain & (owners>0)]=-owners[uncertain & (owners>0)]-1
        if not dominant:
            # Mixed silhouettes must not get a blanket shared identity.
            labels[uncertain & (owners>0)]= -1
            for d in decisions:
                i=d.get('mask')
                if (type(i) is int and 0<=i<len(masks) and masks[i] is not None
                        and any(tentative(s) for s in d.get('segments',[]))):
                    flagged=np.asarray(masks[i],bool)&(labels>0)
                    labels[flagged]=-labels[flagged]-1
        # Even an empty SAM frame can contain calibrated support. Do not
        # fill a mixed silhouette with a blanket shared identity.
        labels[~covered]=measured[~covered]
        tentative_pixels=covered & (labels==0) & (measured>0)
        labels[tentative_pixels]=-measured[tentative_pixels]-1
    labels[covered&(labels==0)]=-1
    return _freeze(robot,session,rgb_stamp,receipt,bgr,labels)


def _footprint_palette(original):
    """Same sorted signed-ID palette without sorting a full camera when IDs
    occupy a short integer range. Bound the scratch histogram even for a
    malformed or very old, sparsely numbered source session.
    """
    lo,hi=int(original.min()),int(original.max())
    if hi-lo<=4095:
        ix=original-lo
        used=np.flatnonzero(np.bincount(ix.ravel(),minlength=hi-lo+1))
        values=[int(i)+lo for i in used]
    else:
        v,ix=np.unique(original,return_inverse=True)
        values=list(map(int,v))
        used=None
    names=[str(e) for e in sorted({x if x>0 else -x-1 for x in values if x>0 or x< -1})]
    slots={name:i+1 for i,name in enumerate(names)}
    mapped=np.array([slots[str(x)] if x>0 else -slots[str(-x-1)]-1 if x< -1 else x for x in values],np.int32)
    if used is not None:
        lut=np.zeros(hi-lo+1,np.int32);lut[used]=mapped
        return names,lut[ix]
    return names,mapped[ix].reshape(original.shape)


def add_scoped_footprints(frame, footprints, native_shape):
    """Paint only an independently measured local region, not its coarse SID.

    Signed tentative IDs and existing confident owners retain their original
    names; disagreement by two new silhouettes is unknown. A named palette
    avoids manufacturing an integer that might collide with native entity IDs.
    """
    if not footprints:return frame
    step=projection_step(native_shape)
    original=frame.owners
    if frame.local_ids:
        names=list(frame.local_ids);out=original.copy()
    else:
        names,out=_footprint_palette(original)
    available=(out==0)|(out==-1)
    slots={name:i+1 for i,name in enumerate(names)}
    if len(set(slots)|{eid for eid,_ in footprints})>256:
        # Preserve native camera/recording semantics under dictionary pressure.
        return frame
    for eid,pixels in footprints:
        if eid not in slots:names.append(eid);slots[eid]=len(names)
        area=pixels[::step,::step]&available
        out[area]=np.where((out[area]==0)|(out[area]==-1),slots[eid],-2**30)
    out[out==-2**30]=-1
    return replace(frame,owners=np.frombuffer(out.tobytes(),np.int32).reshape(out.shape),local_ids=tuple(names))


def projection_from_keyframe(frame, received_monotonic):
    """Prefer exact archived local ownership, else only measured samples and calibrated planes."""
    from collab_camera_archive import decode
    restored=decode(frame,received_monotonic)
    if restored is not None:return restored
    bgr,depth,K=(frame.get(k) for k in ('rgb','depth','K'))
    if any(x is None for x in (bgr,depth,K)):return None
    bgr,depth,K=map(np.asarray,(bgr,depth,K))
    if (depth.ndim!=2 or not depth.size or bgr.shape!=(*depth.shape,3) or bgr.dtype!=np.uint8 or
            K.shape!=(3,3) or not np.isfinite(K).all() or min(K[0,0],K[1,1])<=0):return None
    step=projection_step(depth.shape)
    bgr,depth=bgr[::step,::step],depth[::step,::step]
    h,w=depth.shape
    lo=np.full(h*w,2**31-1,np.int32);hi=np.full(h*w,-2,np.int32)
    slots={}
    surfaces=frame.get('surfaces',[])
    mask_slots=_track_slots(s.get('entity_id') for s in surfaces)
    bits=np.zeros(h*w,_mask_dtype(len(mask_slots))) if mask_slots else None
    for s in surfaces:
        pts=np.asarray(s.get('points_camera',[]))
        if pts.ndim!=2 or pts.shape[1]!=3:continue
        pts=pts[np.isfinite(pts).all(1)&(pts[:,2]>.01)]
        z=pts[:,2]
        pix=(pts[:,:2]/z[:,None]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]])/step
        inside=((pix>=-.5)&(pix<[w-.5,h-.5])).all(1)
        u,v=np.rint(pix[inside]).astype(np.intp).T; z=z[inside]
        local=s.get('entity_id')
        is_mask=isinstance(local,str) and local.startswith(('mask:','floor:','wall:'))
        if is_mask and local not in mask_slots:local=_OVERFLOW
        if not is_mask:slot=slots.setdefault(str(local),len(slots)+1) if local is not None else -1
        # Small point markers, not a guessed surface filling the space between
        # samples. Range-test both the center and each marker pixel.
        tol=.02+.005*z
        visible=np.isfinite(depth[v,u])&(np.abs(depth[v,u]-z)<=tol)
        u,v,z,tol=(a[visible] for a in (u,v,z,tol))
        for dx,dy in ((0,0),(1,0),(-1,0),(0,1),(0,-1)):
            x,y=u+dx,v+dy
            ok=(x>=0)&(y>=0)&(x<w)&(y<h);x,y=x[ok],y[ok]
            ok=np.abs(depth[y,x]-z[ok])<=tol[ok]
            idx=y[ok]*w+x[ok]
            if is_mask:np.bitwise_or.at(bits,idx,1<<mask_slots[local])
            else:np.minimum.at(lo,idx,slot);np.maximum.at(hi,idx,slot)
    hit=hi!=-2
    if not np.any(hit) and (bits is None or not bits.any()):return None
    labels=np.where(hit,np.where(lo==hi,hi,-1),0).reshape(h,w)
    base=_freeze(frame['robot_id'],frame['session_id'],frame.get('rgb_stamp_ns') or frame['stamp_ns'],
                 received_monotonic,bgr,labels,slots)
    if bits is not None and any(k.startswith('floor:') for k in mask_slots):
        from collab_floor_tracks import recorded_floor_overlay
        floor=recorded_floor_overlay(frame)
        if floor is not None:
            eid,mask=floor
            if eid in mask_slots:
                bit=bits.dtype.type(1<<mask_slots[eid])
                bits&=~bit  # sparse marker dilation may cross a silhouette
                bits[mask[::step,::step].ravel()]|=bit
    if bits is not None and any(k.startswith('wall:') for k in mask_slots):
        from collab_wall_tracks import recorded_wall_overlays
        for eid,mask in recorded_wall_overlays(frame):
            if eid in mask_slots:
                bit=bits.dtype.type(1<<mask_slots[eid])
                bits&=~bit
                bits[mask[::step,::step].ravel()]|=bit
    base=replace(base,evidence_kind='sparse_recorded_support')
    return _with_mask_bits(base,bits.reshape(h,w),mask_slots) if bits is not None else base


def shared_bgr(global_id):
    """A stable swatch from the complete canonical ID, independent of input rover/order."""
    d=hashlib.sha256(str(global_id).encode('utf-8')).digest()
    hue=int.from_bytes(d[:4],'big')/2**32
    return tuple(round(255*v) for v in reversed(colorsys.hsv_to_rgb(hue,.80,.96)))


def _style(slot, ids, confirmed):
    if slot==0:return None
    if slot==-1:return ('Unassigned',UNKNOWN_BGR,None)
    ambiguous=slot<0
    idx= -slot-1 if ambiguous else slot
    eid=ids[idx-1] if ids else str(idx)
    shared=confirmed.get(eid) if not ambiguous else None
    if isinstance(shared,str) and SHARED_ID_PATTERN.fullmatch(shared):
        return ('Shared '+shared, shared_bgr(shared), shared)
    return ('Local '+('E' if eid.isdecimal() else '')+eid+('?' if ambiguous else ''),
            TENTATIVE_BGR if ambiguous else LOCAL_BGR,None)


def render_shared_projection(frame, confirmed):
    """JPEG bytes, for callers which don't need visible identity metadata."""
    return render_shared_projection_with_ids(frame, confirmed)[0]


def recovered_camera_frame(frame, prediction, labels, depth, base, stride):
    """Lift only newly measured local ownership; do not modify the source frame.

    The native palette may be implicit. Converting the entire frame (not just
    the strided sample) preserves all original labels, including tiny objects
    visible only between grid sites and signed pending labels. Reject a cell
    where its depth or native owner changes; never overwrite a positive site.
    """
    src=frame.owners
    raw=src[::stride,::stride]; z=depth[::base,::base]
    if (z.shape!=src.shape or prediction.shape!=raw.shape or prediction.dtype.kind!='i'):
        return frame
    delta=((raw==0)|(raw==-1))&(prediction>0)
    if not delta.any():return frame
    slots=np.unique(prediction[delta])
    if len(labels)>4096 or slots[-1]>len(labels):return frame
    if frame.local_ids:names,out=list(frame.local_ids),src.copy()
    else:names,out=_footprint_palette(src)
    idx={n:i+1 for i,n in enumerate(names)}
    if len(names)+len(slots)>4096:return frame
    changed=np.zeros(raw.shape,np.int32)
    for slot in slots:
        name=labels[slot-1]
        if not isinstance(name,str) or not name:return frame
        if name not in idx:
            names.append(name);idx[name]=len(names)
        changed[delta&(prediction==slot)]=idx[name]
    h,w=src.shape
    def expand(a): return a.repeat(stride,axis=0).repeat(stride,axis=1)[:h,:w]
    nearest=expand(z[::stride,::stride])
    area=expand(changed)
    valid=(area>0)&(src==expand(raw))&np.isfinite(z)&(z>0)&np.isfinite(nearest)&(nearest>0)
    valid[valid]=np.abs(z[valid]-nearest[valid])<.022+.008*nearest[valid]
    if not valid.any():return frame
    out[valid]=area[valid]
    return replace(frame,owners=np.frombuffer(out.tobytes(),np.int32).reshape(src.shape),local_ids=tuple(names))


def arbitrated_measured_frame(frame, fixed, prediction, labels, depth, base, stride):
    """Only add a reviewed identity at the exact measured sensor lattice site.

    Unlike the existing C preview, never extend a new claim to a cell around
    a sample, even on a flat surface. 'frame' is the independent C preview,
    not the archived ownership or the shared-ID source.
    """
    src=frame.owners;sample=src[::stride,::stride];z=depth[::base*stride,::base*stride]
    if (fixed.shape!=sample.shape or prediction.shape!=sample.shape or z.shape!=sample.shape or
        prediction.dtype.kind!='i'):raise ValueError('Invalid arbitration output grid')
    delta=(fixed<=0)&(prediction>0)
    if not delta.any():return frame
    if np.any((sample[delta]>0)|~np.isfinite(z[delta])|(z[delta]<=0)):
        raise ValueError('Arbitration disputed a confident or unmeasured site')
    names,out=(list(frame.local_ids),src.copy()) if frame.local_ids else _footprint_palette(src)
    slots=np.unique(prediction[delta]);ids={name:i+1 for i,name in enumerate(names)}
    if len(labels)>4096 or slots[-1]>len(labels):raise ValueError('Invalid arbitration palette')
    measured=out[::stride,::stride]
    for slot in slots:
        name=labels[slot-1]
        if not isinstance(name,str) or not name:raise ValueError('Invalid arbitration name')
        if name not in ids:names.append(name);ids[name]=len(names)
        measured[delta&(prediction==slot)]=ids[name]
    if len(names)>4096:raise ValueError('Arbitration palette is full')
    return replace(frame,owners=np.frombuffer(out.tobytes(),np.int32).reshape(src.shape),local_ids=tuple(names))


def render_recovered_camera(frame):
    keys,inv,counts=np.unique(frame.owners,return_inverse=True,return_counts=True)
    inv=inv.reshape(frame.owners.shape)
    styles=[]
    for slot in keys:
        style=_style(slot,frame.local_ids,{})
        if slot>0:
            eid=frame.local_ids[slot-1] if frame.local_ids else str(slot)
            label=('Object '+eid.partition('object:local:')[2] if eid.startswith('object:local:') else style[0])
            style=(label,shared_bgr(f'{frame.robot_id}:{frame.session_id}:{eid}'),None)
        styles.append(style)
    return _render_labels(frame,keys,inv,counts,styles)[0]


def _label_styles(frame,confirmed):
    """Classify the actual visible raster once (also used by the offline pixel judge)."""
    owners=frame.owners
    keys,inverse,counts=np.unique(owners,return_inverse=True,return_counts=True)
    inverse=inverse.reshape(owners.shape)
    styles=[_style(int(k),frame.local_ids,confirmed) for k in keys]
    if frame.mask_owners is not None:
        lookup=list(keys);bits=frame.mask_owners
        # A wall is a BACKGROUND explanation. Where an independently linked
        # object already owns the pixels, don't repaint or suppress it.
        wall_bits=sum(1<<i for i,k in enumerate(frame.mask_ids) if k.startswith('wall:'))
        if wall_bits:
            object_bits=sum(1<<i for i,k in enumerate(frame.mask_ids) if not k.startswith('wall:')
                            and isinstance(confirmed.get(k),str) and SHARED_ID_PATTERN.fullmatch(confirmed[k]))
            native_linked=np.asarray([bool(s and s[2]) for s in styles])[inverse]
            keep_object=native_linked|((bits&bits.dtype.type(object_bits))!=0)
            bits=bits.copy();bits[keep_object]&=~bits.dtype.type(wall_bits)
        groups={}
        for slot,eid in enumerate(frame.mask_ids):
            if eid==_OVERFLOW:continue
            gid=confirmed.get(eid)
            if isinstance(gid,str) and SHARED_ID_PATTERN.fullmatch(gid):
                groups[gid]=groups.get(gid,0)|(1<<slot)
        # No linked mask: keep the independent native projection intact. Where a
        # linked mask competes with another local hypothesis, every covering
        # track must agree. Do not fall back to a conflicting native shared ID.
        for gid,member_bits in groups.items():
            agreed_bits=bits.dtype.type(member_bits)
            pixels=(bits&agreed_bits)!=0
            if not pixels.any():continue
            base_ok=np.array([not s or not s[2] or s[2]==gid for s in styles])
            conflict=pixels & (((bits&~agreed_bits)!=0) | ~base_ok[inverse])
            inverse[pixels & ~conflict]=len(styles)
            styles.append(('Shared '+gid,shared_bgr(gid),gid));lookup.append(len(lookup)+1)
            if conflict.any():
                inverse[conflict]=len(styles)
                styles.append(('Unassigned',UNKNOWN_BGR,None));lookup.append(-1)
        keys=np.asarray(lookup);counts=np.bincount(inverse.ravel(),minlength=len(styles))
    return keys,inverse,counts,styles


def render_shared_projection_with_ids(frame, confirmed):
    """Return JPEG bytes, sorted visible confirmed IDs and a truncation flag.

    Visibility means that the mask raster contributed a positively owned shared
    region to *this* render, not that a text chip fit or a linked object exists
    elsewhere in either source map.
    """
    keys,inverse,counts,styles=_label_styles(frame,confirmed)
    return _render_labels(frame,keys,inverse,counts,styles)


def _render_labels(frame,keys,inverse,counts,styles):
    bgr=frame.bgr;owners=frame.owners
    visible=sorted({s[2] for s,n in zip(styles,counts) if n and s and s[2] is not None})
    palette=np.asarray([s[1] if s else (0,0,0) for s in styles],np.uint8)
    surface=palette[inverse]
    out=cv2.addWeighted(bgr,.44,surface,.56,0)
    painted=np.array([s is not None for s in styles])[inverse]
    out[~painted]=bgr[~painted]
    edge=np.zeros(owners.shape,bool)
    edge[:,1:]|=inverse[:,1:]!=inverse[:,:-1];edge[:,:-1]|=inverse[:,1:]!=inverse[:,:-1]
    edge[1:,:]|=inverse[1:,:]!=inverse[:-1,:];edge[:-1,:]|=inverse[1:,:]!=inverse[:-1,:]
    edge&=painted
    out[edge]=surface[edge]
    h,w=owners.shape
    # Bounded annotation work on crowded views. A chip may go just outside its
    # region; retain its pointer so labels never claim a neighbouring object.
    occupied=[]; named=set()
    priority=lambda i:(0 if styles[i][2] is not None else 2 if keys[i]==-1 else 1,-counts[i],int(keys[i]))
    for i in sorted((i for i,s in enumerate(styles) if s and counts[i] and (keys[i]!=-1 or counts[i]>=6)),key=priority)[:96]:
        if len(occupied)>=64:break
        label,col,_=styles[i]
        if label in named:continue
        ys,xs=np.nonzero(inverse==i)
        # Robust anchor lies on ACTUAL support, even for a ring or sparse data.
        cx,cy=float(np.median(xs)),float(np.median(ys))
        pick=np.argmin((xs-cx)**2+(ys-cy)**2); x,y=int(xs[pick]),int(ys[pick])
        font=cv2.FONT_HERSHEY_SIMPLEX; scale=max(.36,min(.54,w/1250))
        (tw,th),desc=cv2.getTextSize(label,font,scale,1)
        bw,bh=tw+8,th+desc+4
        if bw>w or bh>h:continue
        for dy,dx in ((-bh-2,0),(3,0),(-bh-2,-bw+10),(3,-bw+10),(-2*bh,0),(bh+3,0)):
            l=int(np.clip(x+dx,0,w-bw));t=int(np.clip(y+dy,0,h-bh));r,b=l+bw,t+bh
            if any(l<rr and r>ll and t<bb and b>tt for ll,tt,rr,bb in occupied):continue
            cv2.line(out,(x,y),(int(np.clip(x,l,r-1)),int(np.clip(y,t,b-1))),col,1)
            cv2.rectangle(out,(l,t),(r-1,b-1),(30,30,30),-1)
            cv2.rectangle(out,(l,t),(l+2,b-1),col,-1)
            cv2.putText(out,label,(l+5,t+th+1),font,scale,(250,250,250),1,cv2.LINE_AA)
            occupied.append((l,t,r,b));named.add(label);break
    ok,data=cv2.imencode('.jpg',out,[int(cv2.IMWRITE_JPEG_QUALITY),89])
    if not ok:raise ValueError('Unable to encode shared entity projection')
    return data.tobytes(),tuple(visible[:MAX_VISIBLE_SHARED_IDS]),len(visible)>MAX_VISIBLE_SHARED_IDS
