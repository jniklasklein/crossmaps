"""Offline trial only: materialize only eSAM masks that could reach native NMS.

Single-image EfficientSAM returns independently bicubic-resized alternatives
plus their predicted IoUs. Ranking and the IoU floor depend only on those
scores, not on the resized masks. Keep native ties, pixel center convention,
threshold inclusivity, stability resolution, and input order.
"""
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image


def winning_rasters(low, predicted, run_shape, min_iou):
    """Return original query order; interpolation matches EfficientSAM.predict_masks."""
    if low.ndim != 5 or low.shape[0] != 1 or predicted.shape != low.shape[:3]:
        raise ValueError("Expected one image with aligned eSAM query and alternative axes")
    # The score plane is tiny. Doing the selection on CPU avoids a GPU
    # nonzero synchronization; only selected logits cross the device boundary.
    scores = predicted.detach()[0].float().cpu().numpy()
    best = np.argmax(scores, axis=1)
    best_scores = scores[np.arange(len(scores)), best]
    # Mirror native "if score < minimum: continue" including NaN semantics.
    keep = np.flatnonzero(~(best_scores.astype(np.float64) < min_iou))
    if len(keep) == 0:
        return np.empty((0, *run_shape), np.float32), best_scores[keep]
    # Preserve the interpolation's independent (N,C) planes, resizing just
    # the winning channel. The released eSAM decoder uses bicubic, not linear.
    selected = low[0, torch.as_tensor(keep, device=low.device),
                   torch.as_tensor(best[keep], device=low.device)][:, None]
    logits = F.interpolate(selected, tuple(run_shape), mode="bicubic", align_corners=False)
    return logits[:, 0].detach().float().cpu().numpy(), best_scores[keep]


def stable_camera_rasters(logits, scores, camera_shape, offset, min_stability):
    """Same model-scale stability score. Resize to camera pixels only on success."""
    inner = np.count_nonzero(logits >= offset, axis=(1, 2)).astype(np.float32)
    outer = np.count_nonzero(logits >= -offset, axis=(1, 2)).astype(np.float32)
    stability = inner / np.maximum(outer, 1.0)
    keep = np.flatnonzero(stability.astype(np.float64) >= min_stability)
    h, w = camera_shape
    masks = []
    for i in keep:
        mask = logits[i] >= 0
        if mask.shape != (h,w):
            mask = np.asarray(Image.fromarray(mask.astype(np.uint8)).resize((w,h), Image.Resampling.NEAREST)) != 0
        masks.append(mask)
    return masks, scores[keep], stability[keep]


def experimental_segment(node,rgb):
    """Same RGB preprocessing, prompts, grouping, thresholds and NMS as the node.

    The live option was rejected after it increased measured MPS latency.
    """
    from segment_prompts import detail_prompts
    H,W=rgb.shape[:2]
    val=lambda k:node.get_parameter(k).value
    max_side=int(val('esam_input_max_side'))
    if max_side>0 and max(H,W)>max_side:
        scale=max_side/max(H,W)
        rh,rw=max(1,int(round(H*scale))),max(1,int(round(W*scale)))
        run=np.asarray(Image.fromarray(rgb).resize((rw,rh),Image.Resampling.BILINEAR))
    else:
        rh,rw=H,W;run=rgb
    seeds=node.make_esam_grid_prompts(rw,rh)
    extra=detail_prompts(run,seeds,int(val('esam_detail_prompts')))
    img=torch.from_numpy(run.astype(np.float32)/255.).permute(2,0,1).unsqueeze(0).to(node.device)
    masks,scores,stabilities=[],[],[]
    with node.inference_lock,torch.no_grad():
        embedding=node.esam_model.get_image_embeddings(img)
        for batch in ((seeds,extra) if len(extra) else (seeds,)):
            points=torch.from_numpy(batch).view(1,len(batch),1,2).to(node.device)
            labels=torch.ones((1,len(batch),1),dtype=torch.int64,device=node.device)
            low,pred=node.esam_model.predict_masks(embedding,points,labels,True,rh,rw,-1,-1)
            chosen,score=winning_rasters(low,pred,(rh,rw),float(val('esam_min_iou_pred')))
            rows,sc,st=stable_camera_rasters(chosen,score,(H,W),
                max(1e-4,float(val('esam_stability_logit_offset'))),float(val('esam_min_stability_score')))
            masks.extend(rows);scores.extend(sc);stabilities.extend(st)
            del low,pred,chosen
    return node.filter_esam_masks(masks,np.asarray(scores,np.float32),H*W,stability_scores=np.asarray(stabilities,np.float32))
