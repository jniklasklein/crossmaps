"""E26: packets for causal, peer-to-peer measurement requests (not ROS transport)."""
import struct
import zlib

import cv2
import numpy as np

from collab_retrieval_exchange import _GlobalIndex
from full_data import file_hash
from graph_parts25 import archive
from graph_search25 import SPACE
from paired_prepare import ORDER


def packet(key, kind, data=b''):
    header = (kind + ':' + key + '\n').encode()
    return struct.pack('<I', len(header)+len(data)) + header + data


def nodes(part):
    buf = bytearray(struct.pack('<I', len(part['nodes'])))
    for point, support in zip(part['nodes'], part['support'], strict=True):
        buf += struct.pack('<5dI', *point, len(support))
        buf += np.asarray(support, '<u4').tobytes()
    return bytes(buf)


def texture(part, codes):
    # Recreate exact RootSIFT at receiver. No corpus dictionary.
    selected = codes[part['ids']]
    roots = selected.astype(np.float32)
    roots = np.sqrt(roots/np.maximum(1., roots.sum(axis=1, keepdims=True)))
    if selected.dtype != np.uint8 or not np.array_equal(roots, part['desc']):
        raise ValueError('Lossy descriptor transmission')
    raw = (struct.pack('<I', len(roots)) + np.asarray(part['xyz'], '<f8').tobytes()
           + np.asarray(part['index'], '<i4').tobytes() + selected.tobytes())
    return zlib.compress(raw, 1)


# No fitted vocabulary or full-dataset statistics. Four independent 16-bit
# locality-sensitive words per root, signed relative to that root's own mean.
PLANES = np.random.default_rng(26).standard_normal((128,64)).astype(np.float32)


def sketch(near):
    d = near['desc']
    bits = ((d-d.mean(1,keepdims=True)) @ PLANES) > 0
    return np.packbits(bits, axis=1).tobytes()


def decode(payload):
    words = np.frombuffer(payload, '<u2').reshape(-1,4).astype(np.int32)
    # Binary presence per view: identical repetitions cannot vote twice.
    return np.unique(words + (np.arange(4, dtype=np.int32)<<16))


def make_packets(job, frames, bank):
    out, views, codes = {}, {}, {}
    idx = _GlobalIndex()
    for name in ORDER:
        with np.load(archive(job, name, True), allow_pickle=False) as data:
            codes[name] = data['desc']
    with np.load(job/'results/dino.npz', allow_pickle=False) as data:
        for key in frames:
            idx.add(dict(id=key, global_descriptor=data[key], feature_space_id=SPACE))
    for key, c in frames.items():
        path = job/'data'/c['name']/(key+'.npz')
        if file_hash(path) != c['sha256']:
            raise ValueError('Different camera')
        with np.load(path, allow_pickle=False) as data:
            gray = cv2.resize(cv2.cvtColor(data['rgb'], cv2.COLOR_BGR2GRAY), (64,48))
        gray32 = gray.astype(np.float32)
        views[key] = dict(T_local_camera=c['camera'],
                          _view_thumbnail=(gray32-float(gray32.mean()))/max(10.,float(gray32.std())))
        near, wide = bank[key]['near'], bank[key]['wide']
        compact = sketch(near)
        body = np.asarray([c['level'], c['level_camera']], '<f8').tobytes()
        directory = (struct.pack('<QQ', c['t'], c['elapsed_ns']) + body
                     + np.asarray(c['K'], '<f8').tobytes() + idx.encode(key))
        # Uncompressed 8-bit thumbnail permits exactly the original view test.
        lengths = dict(context=len(packet(key,'context',compact)),
                       gray=len(packet(key,'gray',gray.tobytes())),
                       layout=len(packet(key,'layout',nodes(near)+nodes(wide))),
                       texture=len(packet(key,'roots',texture(near, codes[c['name']]))),
                       rgbd=len(packet(key,'camera'))+path.stat().st_size)
        directory += struct.pack('<5I', *lengths.values())
        lengths['summary'] = len(packet(key,'index',directory))
        out[key] = dict(cost=lengths, words=decode(compact), level=c['level'],
                        nodes=wide['nodes'], confidence=np.array(
                            [len(s)/(len(s)+2.) for s in wide['support']]))
    return out, views, idx
