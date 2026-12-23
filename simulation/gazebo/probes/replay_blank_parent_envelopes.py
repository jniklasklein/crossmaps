"""Exploratory substrate control: can independently measured, unowned masks help?

No inferred labels or simulator truth during prediction. Tries new SOURCE-LOCAL
IDs for compact proposal silhouettes which did not have an established owner,
instead of claiming that aliasing existing child IDs can fill missing data.
Two offline-only renderings use identical tracks and cannot write native or
shared packets. This is separate from the opt-in parent alias layer.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

from replay_local_parents import clip_order, digest, load_capture
from collab_local_parents import _different, _extract, _match


def color_signature(image, mask):
    pts = image[mask]
    h = np.concatenate([np.bincount(pts[:,k] // 16, minlength=16) for k in range(3)])
    v = np.sqrt(h.astype(np.float32))
    return v / max(np.linalg.norm(v), 1e-8)


def competing_parts(region, proposals, lab):
    """Withhold new whole-object claims when there are rival explanations.

    Two disjoint nested proposals or a strong internal material step are
    ambiguities, NOT proof of two objects. Multicolored objects may abstain.
    """
    m = region.pixels
    sub = []
    for q in proposals:
        if .12*region.area <= q.area <= .78*region.area and (m & q.pixels).sum() >= .94*q.area:
            if any((v.pixels & q.pixels).sum() < .08*min(v.area,q.area) for v in sub):
                return True
            sub.append(q)
    y,x = np.nonzero(m)
    if len(x)<32:
        return False
    sl = np.s_[y.min():y.max()+1,x.min():x.max()+1]
    m, block = m[sl], lab[sl].astype(np.float32)
    v = block[m]
    spread = np.ptp(np.percentile(v, [15,85], axis=0), axis=0)
    axis = int(spread.argmax())
    if spread[axis] < 24:
        return False
    lo, hi = np.percentile(v[:,axis], [20,80])
    select = block[:,:,axis] > .5*(lo+hi)
    if min(np.count_nonzero(m & select), np.count_nonzero(m & ~select)) < .18*len(v):
        return False
    edges = hard = 0
    for a,b in ((np.s_[:-1,:],np.s_[1:,:]), (np.s_[:,:-1],np.s_[:,1:])):
        boundary = m[a]&m[b]&(select[a]!=select[b])
        delta = block[a][boundary]-block[b][boundary]
        edges += len(delta)
        hard += int(np.count_nonzero((delta**2).sum(axis=1) > 18**2))
    return hard>=4 and hard>=.6*edges


class BlankEnvelopes:
    def __init__(self):
        self.tracks = {}
        self.count = 0
        self.key = None

    def observe(self, capture, raw, masks, step):
        stamp = capture['stamp_ns']
        token = capture['calibration_id']
        if token != self.key:
            self.tracks.clear()
        self.key = token
        self.tracks = {k:v for k,v in self.tracks.items() if stamp-v[2] <= 90_000_000_000}
        z = np.ascontiguousarray(capture['depth'][::step, ::step], dtype=np.float32)
        p = capture['T_local_camera']
        regs = _extract(np.zeros_like(raw), (), masks, z, capture['K'], p, step, (), allow_blank=True)
        # A proposal dominated by a confident native owner already has an ID.
        # Do not let a neighboring *unclaimed* patch spawn a second identity
        # from that silhouette. There are no appearance- or class-specific rules.
        proposals = regs
        regs = [r for r in regs if np.count_nonzero(raw[r.pixels]>0) <= .1*r.area]
        lab = cv2.cvtColor(capture['rgb'][::step, ::step], cv2.COLOR_BGR2LAB)
        ambiguous = [competing_parts(r,proposals,lab) for r in regs]
        for r in regs:
            r.shape.descriptor = color_signature(capture['rgb'][::step, ::step], r.pixels)
        keys = list(self.tracks)
        scores = np.zeros((len(regs), len(keys)))
        for i,r in enumerate(regs):
            for j,k in enumerate(keys):
                result = _match(r.shape, self.tracks[k][0])
                if result and result[1] >= .58 and result[2] >= .75 and result[3] >= .87:
                    scores[i,j] = result[0]
        support = []
        for i,r in enumerate(regs):
            if not len(keys) or scores[i].max() == 0:
                if len(self.tracks)<64:
                    self.count += 1
                    self.tracks[self.count] = (r.shape, p.copy(), stamp, False, ambiguous[i])
                continue
            j = int(scores[i].argmax())
            rival = max(np.max(np.delete(scores[i],j), initial=0), np.max(np.delete(scores[:,j],i), initial=0))
            if scores[i,j] - rival < .10:
                continue
            k = keys[j]
            shape, anchor, _, confirmed, anchor_ambiguous = self.tracks[k]
            confirmed = confirmed or _different(p, anchor)
            self.tracks[k] = (shape, anchor, stamp, confirmed, anchor_ambiguous)
            if confirmed:
                support.append((k, r.pixels, not (anchor_ambiguous or ambiguous[i])))
        # Simultaneous, overlapping parent explanations do not get resolved
        # by proposal order. A positive output requires a unique *current* mask.
        output = np.zeros(raw.shape, np.int32)
        veto = np.zeros(raw.shape, bool)
        for k, mask, safe in support:
            output[mask] = np.where(output[mask]==0, k, -1)
            if not safe:
                veto |= mask
        return output, np.where(veto, 0, output)


def attach(raw, ids, output, include_tentative=False):
    # 0 = untouched, -1 = measured but unassigned; <= -2 is a tentative ID.
    writable = ((raw <= 0) if include_tentative else ((raw == -1) | (raw == 0))) & (output > 0)
    if not writable.any():
        return raw,ids
    names = list(ids)
    # This is the native recorder's positive integer namespace when no palette
    # is supplied. Include tentative slots too so signs keep their meaning.
    if not names:
        names = [str(i) for i in range(1, int(np.abs(raw).max(initial=0))+1)]
    new = raw.astype(np.int32, copy=True)
    for k in np.unique(output[writable]):
        label = f'experiment:measured-envelope:{int(k)}'
        if label in names:
            raise ValueError('Reserved namespace collision')
        names.append(label)
        new[writable & (output==k)] = len(names)
    return new,names


def predict(clip, native, control, out):
    frozen = json.loads((native/'record.json').read_bytes())
    if digest(clip/'manifest.json') != frozen['manifest_sha256']:
        raise ValueError('Wrong sensor clip')
    order = clip_order(json.loads((clip/'manifest.json').read_bytes()))
    if len(order)!=len(frozen['input_sha256']):
        raise ValueError('Incomplete frozen clip')
    out.mkdir(exist_ok=False)
    states = {}
    arms = ('unclaimed_only','including_tentative','guarded_unclaimed','guarded_including_tentative')
    counts = {a:Counter() for a in arms}
    journals = {a:[] for a in arms}
    times = []
    packet_digest = hashlib.sha256()
    for i,(t,r,p) in enumerate(order):
        if digest(clip/p) != frozen['input_sha256'][i]:
            raise ValueError('Source digest mismatch')
        packet_digest.update(bytes.fromhex(digest(control/'shared_inputs'/p)))
        with np.load(clip/p, allow_pickle=False) as sensor:
            f = load_capture(control/'shared_inputs', r, t, sensor)
        key = (r, f['session_id'])
        if not f['integration_allowed']:
            if key in states:
                states[key].tracks.clear()
            continue
        if key not in states:
            states[key] = BlankEnvelopes()
        with (np.load(control/'rasters'/p, allow_pickle=False) as src,
              np.load(native/'control/proposals'/p, allow_pickle=False) as bank):
            if int(src['stamp_ns'])!=t or int(bank['stamp_ns'])!=t:
                raise ValueError('Frame mismatch')
            raw,ids = src['owners'], list(map(str,src['local_ids']))
            masks = np.unpackbits(bank['bits'][:96], axis=-1, count=int(bank['width'])).astype(bool)
            start = time.perf_counter()
            fill, guarded = states[key].observe(f, raw, masks, int(bank['step']))
            times.append((time.perf_counter()-start)*1000)
        for a in arms:
            owners,pal = attach(raw,ids,guarded if a.startswith('guarded') else fill,
                                include_tentative=a.endswith('including_tentative'))
            if not np.array_equal(owners[raw>0], raw[raw>0]):
                raise AssertionError('Modified certain native ownership')
            n = int(np.count_nonzero(raw!=owners))
            counts[a].update(extra_sites=n,frames_touched=int(n>0),
                             from_untouched=int(((raw==0)&(owners!=raw)).sum()),
                             from_explicitly_unassigned=int(((raw==-1)&(owners!=raw)).sum()),
                             from_tentative=int(((raw< -1)&(owners!=raw)).sum()))
            journals[a].append(dict(stamp=t, robot=r, aliases={}, diagnostics=dict(extra_sites=n)))
            path = out/a/'rasters'/p
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as fd:
                np.savez_compressed(fd, owners=owners, local_ids=np.asarray(pal,str),stamp_ns=t)
    for a in arms:
        (out/a/'journal.json').write_text(json.dumps(journals[a]))
    (out/'receipt.json').write_text(json.dumps(dict(manifest_sha256=frozen['manifest_sha256'],
        shared_payloads_sha256=packet_digest.hexdigest(), arm_counts=counts,
        kernel_ms=dict(n=len(times),median=float(np.median(times)),p95=float(np.percentile(times,95)))),
        indent=2))


def compact(study):
    rows = {}
    for arm,a in study['arms'].items():
        delta = a['changed_view_transitions_differing_from_control']
        changes = Counter(e['was']+' -> '+e['now'] for e in delta)
        rows[arm] = dict(by_class=a['by_class'], transitions=a['transitions'],
                         change_since_control=changes, touching_furnishings=a['touching_furnishings'],
                         touching_state_changes=a['neighbor_state_changes'],
                         new_dominant_neighbor_joins=[e for e in a['new_or_repaired_neighbor_joins']
                                                      if e['now']=='same_dominant_owner'],
                         pot_pair_views=a['pot_pairs'],same_dominant_pot_pairs=a['neighbor']['same_dominant_pot_pairs'],
                         pot_clean_views={k:v['clean_owned'] for k,v in a['named_views'].items()
                                          if k.startswith('tile_atrium/terracotta_')},
                         owners_clean_on_multiple_objects_twice=a['owners_clean_on_multiple_objects_twice'],
                         lifetime_pure_repeatable_bilateral=len(a['clean_lifetime_repeatable_bilateral']))
    return dict(schema=1, scope='Frozen native inputs. Separate exploratory mask-first parent substrate, NOT layered on top of the alias arm or passed to the shared matcher.',
                inputs_and_cost=study['inputs_and_cost'], arms=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['predict','grade'])
    p.add_argument('clip',type=Path); p.add_argument('control',type=Path); p.add_argument('out',type=Path)
    p.add_argument('--native',type=Path); p.add_argument('--report',type=Path)
    p.add_argument('--compact',type=Path,help='Also save a compact, versionable summary of the scored arms')
    args = p.parse_args()
    if args.action=='predict':
        if not args.native:
            p.error('Prediction requires --native')
        predict(args.clip,args.native,args.control,args.out)
    else:
        from replay_local_parents import grade
        if not args.report:
            p.error('Grading requires --report')
        grade(args.clip,args.control,args.out,['unclaimed_only','including_tentative','guarded_unclaimed',
                                              'guarded_including_tentative'],args.report)
        if args.compact:
            with args.compact.open('x') as out:
                json.dump(compact(json.loads(args.report.read_bytes())),out,indent=2,sort_keys=True)
                out.write('\n')
