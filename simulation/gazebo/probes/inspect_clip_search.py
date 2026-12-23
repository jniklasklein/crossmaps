"""Local text retrieval over sealed camera evidence, independent of replay decisions."""
from dataclasses import dataclass
import json
import threading

import numpy as np

from collab_clip_query import TextQueryEncoder, unit
from collab_dashboard import QueryUnavailable
from inspect_landmark_views import _bound

# Frozen extraction profiles: E28 annex_features (offline DINO checkout)
# and E30 simulator captures. Never select an encoder by vector width alone.
PROFILES = {
    'crossmaps_dino_clip_v1_1f43d29eaf95e879eef3': ('MobileCLIP2-S2', 'dfndr2b'),
    'crossmaps_dino_clip_v1_b0c988544a9fab456e10': ('MobileCLIP2-S2', 'dfndr2b'),
}


@dataclass(frozen=True)
class Observation:
    frame: int
    ordinal: int
    part: str
    owner: str | None


def request_fields(payload, inventory):
    if not isinstance(payload, dict) or set(payload) != {'scene', 'text'}:
        raise ValueError('Expected a recording and search text.')
    scene, text = payload['scene'], payload['text']
    if not isinstance(scene, str) or scene not in inventory:
        raise ValueError('Unknown recording.')
    if not isinstance(text, str) or not text.isprintable() or not 1 <= len(text.strip()) <= 160:
        raise ValueError('Enter 1–160 printable characters.')
    return scene, text.strip()


def samples(frame, ordinal):
    """Visible measured support in the capture's optical frame, not an inferred mask."""
    with _bound(*frame.features) as data:
        if not 0 <= ordinal < len(json.loads(data['metadata'].item())['surfaces']):
            raise ValueError('Missing observation')
        points = data[f's{ordinal}_points_camera']
    points = points[np.isfinite(points).all(axis=1) & (points[:, 2] > .12) & (points[:, 2] <= 12)]
    p = points @ frame['K'].T
    uv = p[:, :2] / p[:, 2:]
    h, w = frame['depth'].shape[:2]
    points = points[((uv >= 0) & (uv < [w, h])).all(axis=1)]
    return points[::max(1, (len(points)+799)//800)].astype(float).round(5).tolist()


def index(frames):
    rows, vectors, model = [], [], None
    for i, frame in enumerate(frames):
        with _bound(*frame.features) as data:
            meta = json.loads(data['metadata'].item())
            key = PROFILES.get(meta.get('feature_space_id'))
            if not key or (model is not None and key != model):
                raise QueryUnavailable('This recording does not have a supported CLIP space.')
            model = key
            if (meta['id'], meta['robot_id']) != (frame['id'], frame['robot']):
                raise ValueError('Mismatched camera features.')
            for j, part in enumerate(meta['surfaces']):
                v = unit(data.get(f's{j}_clip'))
                if v is None or not data[f's{j}_points_camera'].size:
                    continue
                if v.shape != (512,):
                    raise QueryUnavailable('Unexpected CLIP feature shape.')
                owner = part.get('entity_id')
                rows.append(Observation(i, j, str(part['local_id']),
                                        str(owner) if owner is not None else None))
                vectors.append(v)
    if not rows:
        raise QueryUnavailable('No recorded parts with CLIP and 3D evidence.')
    return model, rows, np.stack(vectors)





class RecordedSearch:
    """One encoder, one recording index, no prompt or disk cache."""
    def __init__(self):
        self.encoder = TextQueryEncoder()
        self.lock = threading.Lock()
        self.frames = self.bank = None

    def search(self, scene, frames, text):
        if not self.lock.acquire(blocking=False):
            raise QueryUnavailable('A recording search is already running. Try again shortly.')
        try:
            if frames is not self.frames:
                self.frames = self.bank = None
                self.bank = index(frames)
                self.frames = frames
            model, rows, vectors = self.bank
            bundle = self.encoder.bundle(model, None, True)
            v = self.encoder.text(bundle, text)
            if v.shape != (vectors.shape[1],):
                raise QueryUnavailable('Text and part feature sizes differ.')
            scores = np.clip(vectors @ v, -1., 1.)
            results, seen_frames, seen_parts = [], set(), set()
            for k in np.argsort(-scores, kind='stable'):
                row = rows[k]
                frame = frames[row.frame]
                identity = (frame['robot'], row.part)
                if row.frame in seen_frames or identity in seen_parts:
                    continue
                points = samples(frame, row.ordinal)
                if not points:
                    continue
                seen_frames.add(row.frame)
                seen_parts.add(identity)
                results.append(dict(frame=row.frame, part=row.part, owner=row.owner,
                                    score=float(scores[k]), points=points))
                if len(results) == 12:
                    break
            return dict(model=model[0], frames=len(frames), parts=len(rows), results=results)
        finally:
            self.lock.release()
