"""Read-only CLIP text retrieval. No scores or labels enter perception or SLAM."""
import base64
import hashlib
import json
import threading
from pathlib import Path

import cv2
import numpy as np

from collab_dashboard import QueryUnavailable


# Versioned defaults that produced historical crossmaps_dino_clip_v1 signatures.
# Never infer compatibility from just the dimensionality of an embedding.
FEATURE_DEFAULTS = dict(clip_model_name='ViT-L-14',clip_pretrained='openai',esam_variant='vitt',esam_checkpoint='',
    use_esam_masks=True,use_dinov2_features=True,dinov2_model_name='dinov2_vits14',dinov2_repo='facebookresearch/dinov2',
    dinov2_local_repo='',dinov2_checkpoint='',dinov2_allow_download=True,dinov2_input_size=518,
    dinov2_mask_min_weight=.35,dinov2_context_ring_tokens=1,dinov2_context_contrast_weight=.35,
    clip_mask_embedding_variants='context',clip_context_margin_frac=.12,clip_context_bg_alpha=.35,clip_mask_min_crop_px=32)


def effective_space(config, robot):
    options = {**config['perception']['parameters'], **next(r for r in config['robots'] if r['id']==robot).get('parameters',{})}
    features = {k: options.get(k,v) for k,v in FEATURE_DEFAULTS.items()}
    digest = hashlib.sha256(json.dumps(features,sort_keys=True).encode()).hexdigest()[:20]
    return (features['clip_model_name'],features['clip_pretrained']), 'crossmaps_dino_clip_v1_'+digest


def request_fields(request, robots):
    if not isinstance(request,dict) or set(request)!={'robot','text','mode'}:
        raise ValueError('Expected text, robot and mode')
    text, robot, mode = (request[k] for k in ('text','robot','mode'))
    if (not isinstance(text,str) or not 0<len(text.strip())<=160 or not text.isprintable() or
            not isinstance(robot,str) or robot not in (*robots,'map') or mode not in ('heatmap','entities')):
        raise ValueError('Enter 1–160 printable characters, a known source, and heatmap or entities.')
    return text.strip(),robot,mode


def unit(x):
    v=np.asarray(x,dtype=np.float32)
    if v.ndim!=1 or not v.size or not np.isfinite(v).all():return None
    length=float(np.linalg.norm(v))
    return v/length if np.isfinite(length) and length>1e-8 else None


def load_cached_encoder(model_key):
    """Offline, lazy replay loader. Use the same weights, preprocessing and tokenizer
    as the packaged fleet presets; never fall back to random weights or downloads."""
    import open_clip
    import torch
    from huggingface_hub import try_to_load_from_cache
    model_name, tag = model_key
    if model_key not in (('MobileCLIP2-S2','dfndr2b'),('ViT-L-14','openai')):
        raise QueryUnavailable('The saved CLIP encoder is not supported for offline replay.')
    pp=open_clip.get_pretrained_cfg(model_name,tag)
    repo=(pp or {}).get('hf_hub','').rstrip('/')
    path=None
    if repo:
        for fname in ('open_clip_model.safetensors','open_clip_pytorch_model.bin'):
            hit=try_to_load_from_cache(repo,fname)
            if isinstance(hit,str) and Path(hit).is_file():
                path=hit
                break
    if not path:
        raise QueryUnavailable('The matching CLIP weights are not cached locally. No download or fallback was attempted.')
    model,_,preprocess=open_clip.create_model_and_transforms(model_name, pretrained=path,pretrained_text=False,
        image_mean=pp.get('mean'),image_std=pp.get('std'),image_interpolation=pp.get('interpolation'),
        image_resize_mode=pp.get('resize_mode'),force_quick_gelu=bool(pp.get('quick_gelu')))
    model.eval()
    if model_name=='MobileCLIP2-S2':
        from timm.utils import reparameterize_model
        model=reparameterize_model(model,inplace=True).eval()
    device='mps' if torch.backends.mps.is_available() else 'cpu'
    return dict(model=model.to(device),preprocess=preprocess,tokenizer=open_clip.get_tokenizer(model_name),
                device=device,inference_lock=threading.Lock())


class TextQueryEncoder:
    def __init__(self):
        self._replay=None
        self._model_key=None

    def bundle(self,key,fleet,replay):
        if not replay:
            native=getattr(fleet,'_models',None)
            if native is None:
                raise QueryUnavailable('The live CLIP encoder is not ready yet.')
            return native
        if self._model_key!=key or self._replay is None:
            try:self._replay=load_cached_encoder(key)
            except (ImportError,RuntimeError,OSError,ValueError) as exc:
                if isinstance(exc,QueryUnavailable):raise
                raise QueryUnavailable('Could not initialize the matching cached CLIP encoder in this environment.') from exc
            self._model_key=key
        return self._replay

    @staticmethod
    def text(bundle,phrase):
        import torch
        prompts=[phrase,'a photo of '+phrase,'a close-up photo of '+phrase]
        tokens=bundle['tokenizer'](prompts).to(bundle['device'])
        with bundle['inference_lock'],torch.inference_mode():
            vectors=bundle['model'].encode_text(tokens).float()
            result=unit(torch.nn.functional.normalize(vectors,dim=-1).mean(0).cpu().numpy())
        if result is None:raise QueryUnavailable('CLIP returned no usable text descriptor.')
        return result

    @staticmethod
    def images(bundle,patches):
        import torch
        from PIL import Image
        vectors=[]
        for offset in range(0,len(patches),4):
            batch=torch.stack([bundle['preprocess'](Image.fromarray(cv2.cvtColor(p,cv2.COLOR_BGR2RGB)))
                               for p in patches[offset:offset+4]]).to(bundle['device'])
            # Release between small batches so mapping can use the shared encoder.
            with bundle['inference_lock'],torch.inference_mode():
                v=bundle['model'].encode_image(batch).float()
                vectors.extend(torch.nn.functional.normalize(v,dim=-1).cpu().numpy())
        return np.asarray(vectors)


def _image_reply(image,values):
    ok,b=cv2.imencode('.jpg',image,[int(cv2.IMWRITE_JPEG_QUALITY),88])
    if not ok:raise QueryUnavailable('Could not draw this frame.')
    return dict(jpeg_base64=base64.b64encode(b).decode('ascii'),width=image.shape[1],height=image.shape[0],
        color_scale=[0.,.4], score_min=float(min(values)) if len(values) else None,
        score_max=float(max(values)) if len(values) else None)


def _tint(bgr,score):
    rgb=cv2.applyColorMap(np.uint8(np.clip(score/.4,0,1)*255),cv2.COLORMAP_INFERNO)
    return cv2.addWeighted(bgr,.44,rgb,.56,0)


def camera_heatmap(bgr,vector,encode_images):
    h,w=bgr.shape[:2]
    if min(h,w)<8:raise QueryUnavailable('The RGB image is too small to query.')
    rows,cols=3,5
    # Square overlaps cover the entire frame; score is a regional image–text
    # cosine, not a per-pixel segmentation, attention map or probability.
    side=min(h,w,max(8,int(np.ceil(max(w/cols,h/rows)*1.65))))
    xs=np.clip(((np.arange(cols)+.5)*w/cols-side/2).astype(int),0,w-side)
    ys=np.clip(((np.arange(rows)+.5)*h/rows-side/2).astype(int),0,h-side)
    patches=[bgr[y:y+side,x:x+side] for y in ys for x in xs]
    encoded=encode_images(patches)
    if encoded.shape!=(rows*cols,vector.size) or not np.isfinite(encoded).all():
        raise QueryUnavailable('RGB crop features do not match this text encoder.')
    score=np.clip(encoded@vector,-1.,1.).astype(np.float32)
    raster=cv2.resize(score.reshape(rows,cols),(w,h),interpolation=cv2.INTER_LINEAR)
    return dict(**_image_reply(_tint(bgr,raster),score),method='15 overlapping RGB crops · text cosine',entities=[])


def camera_entities(frame,projection,vector,shared):
    """Only color positively owned observed pixels, never uncertain or merely similar neighbors."""
    if projection is None:raise QueryUnavailable('No measured entity ownership exists on this capture.')
    emb={}
    for s in frame['surfaces']:
        eid=s.get('entity_id')
        if eid is None:continue
        v=unit(s.get('clip'))
        if v is not None and v.shape==vector.shape:emb.setdefault(str(eid),[]).append(v)
    scores={}
    for eid,vecs in emb.items():
        v=unit(np.mean(vecs,axis=0))
        if v is not None:scores[eid]=float(np.clip(v@vector,-1,1))
    if not scores:raise QueryUnavailable('No matching CLIP descriptors for measured entities on this capture.')
    rank={k:i+1 for i,k in enumerate(scores)}
    owners=projection.owners
    plane=np.zeros_like(owners)
    # Negative slots are uncertain; an ambiguous mask may never supply a label.
    for slot in np.unique(owners[owners>0]):
        eid=projection.local_ids[int(slot)-1] if projection.local_ids else str(slot)
        plane[owners==slot]=rank.get(eid,-1)
    plane[owners<0]=-1
    bits=projection.mask_owners
    if bits is not None:
        for idx,eid in enumerate(projection.mask_ids):
            occupied=(bits&bits.dtype.type(1<<idx))!=0
            if not occupied.any():continue
            proposed=rank.get(eid,-1)
            # Unowned (-1) native pixels can be measured by an explicit mask;
            # tentative native claims (< -1) and incompatible owners stay unknown.
            conflict=occupied & ((owners < -1) | ((bits&(bits-bits.dtype.type(1)))!=0) |
                                  ((owners>0) & (plane!=proposed)))
            plane[occupied]=proposed
            plane[conflict]=-1
    out=projection.bgr.copy()
    groups={}
    # Rank only owners with retained visual evidence in this frame.
    for k,v in scores.items():
        pix=plane==rank[k]; n=int(np.count_nonzero(pix))
        if n:
            gid=shared.get(k)
            group=('shared',gid) if gid else ('local',k)
            groups.setdefault(group,[]).append((k,v,n))
    if not groups:raise QueryUnavailable('No unambiguous visible entity pixels with matching CLIP evidence.')
    rows=[]
    for (scope,gid),items in groups.items():
        items.sort(key=lambda i:(-i[2],i[0]))
        rows.append(dict(local_id=items[0][0],local_ids=[i[0] for i in items],
            shared_id=gid if scope=='shared' else None,pixels=sum(i[2] for i in items),score=float(np.mean([i[1] for i in items]))))
    rows.sort(key=lambda r:(-r['score'],r['local_id']))
    lookup=np.zeros(len(scores)+1,dtype=np.float32)
    for i,row in enumerate(rows):
        row['rank']=i+1
        for k in row['local_ids']:lookup[rank[k]]=row['score']
    pos=plane>0
    colored=_tint(out,lookup[np.maximum(0,plane)])
    out[pos]=colored[pos]
    return dict(**_image_reply(out,[r['score'] for r in rows]),method='visible measured entities · text cosine',
                ownership_basis=projection.evidence_kind,entities=rows[:32])
