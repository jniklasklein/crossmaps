"""Run MIT-ACL ROMAN v0.1.3's mapping frontend on an E17 route, without GT.

Run as a standalone process in an isolated environment. In addition to
full_data, use upstream ROMAN 767c4016 and its matching clipperpy, FastSAM
4d153e9 (ultralytics 8.0.120), OpenAI CLIP a1d0717, yolov7-package 0.0.13,
robotdatapy 1.1.0, open3d 0.19.0, PyTorch 2.10 and safetensors. No weights
are fetched implicitly. --device controls only the CLIP image tower.
"""
import argparse
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


# The two official release assets contain pickled models, not state dicts.
# Reject every other file; even these two use torch's restricted unpickler.
SHA256 = {
    # github.com/ultralytics/assets/releases/download/v8.4.0/FastSAM-x.pt
    'FastSAM-x.pt': '752cadc2828edb1cd4bc4f9eb587100631af06ea2108f4c9ed56df4755701e76',
    # github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7.pt
    'yolov7.pt': 'd1ac3c74eb96a3eec77949c0f37a06bc272756606ff011d9353f7abff4e0c71d',
    # huggingface.co/timm/vit_large_patch14_clip_224.openai, commit 18d05354
    'open_clip_model.safetensors': '9ce2e8a8ebfff3793d7d375ad6d3c35cb9aebf3de7ace0fc7308accab7cd207e',
}


def _check(file):
    with file.open('rb') as src:
        if file_digest(src, 'sha256').hexdigest() != SHA256[file.name]:
            raise ValueError(f'Unexpected model checksum: {file.name}')


def _checked_prediction(model):
    """Distinguish no boxes from an inference error hidden by FastSAM 4d153e9.

    FastSAM.predict catches every exception and returns None. In the pinned
    version a real empty detection sets predictor.results=[] before Ultralytics
    tries to annotate its first result. Other failures must not count as misses.
    """
    def predict(*args, **kwargs):
        result = model(*args, **kwargs)
        if result is None:
            results = model.predictor.results
            if not isinstance(results, list) or results:
                raise RuntimeError('FastSAM inference failed before returning masks')
        return result
    return predict


def _wrapper(weights, camera):
    import torch
    from torch import nn

    sam, yolo = weights / 'FastSAM-x.pt', weights / 'yolov7.pt'
    _check(sam)
    _check(yolo)

    # Ultralytics 8.0.120 probes the network on import, and creates a user
    # config directory even when YOLO_CONFIG_DIR is provided. Isolate both.
    with TemporaryDirectory() as tmp, patch.dict(
        os.environ, YOLO_CONFIG_DIR=tmp, YOLO_AUTOINSTALL='false', YOLO_VERBOSE='false'
    ), patch.object(Path, 'home', return_value=Path(tmp)), patch(
        'socket.create_connection', side_effect=OSError
    ):
        (Path(tmp) / 'Library/Application Support').mkdir(parents=True)
        (Path(tmp) / '.config').mkdir()
        from ultralytics.nn import modules as sam_nn
        from ultralytics.nn.tasks import SegmentationModel
    # Yolov7 imports wget just for optional auto-downloads. Disable those.
    offline = SimpleNamespace()
    sys.modules.setdefault('wget', offline)
    try:
        from yolov7_package.models import common, yolo as yolo_nn
        from roman.map.fastsam_wrapper import FastSAMWrapper
        from roman.params.fastsam_params import FastSAMParams
    finally:
        if sys.modules.get('wget') is offline:
            del sys.modules['wget']

    def detect_forward(cls, name):
        # FastSAM stores a single reference to Detect.forward via getattr.
        # Never permit unrestricted getattr while deserializing.
        if cls is sam_nn.Detect and name == 'forward':
            return cls.forward
        raise ValueError('Unexpected FastSAM attribute reference')

    allowed = [
        nn.Sequential, nn.ModuleList, nn.Upsample, nn.Conv2d, nn.MaxPool2d,
        nn.ConvTranspose2d, nn.SiLU, nn.BatchNorm2d, SegmentationModel,
        sam_nn.Conv, sam_nn.Concat, sam_nn.C2f, sam_nn.Bottleneck, sam_nn.DFL,
        sam_nn.SPPF, sam_nn.Proto, sam_nn.Segment, sam_nn.Detect,
        (detect_forward, 'builtins.getattr'),
        (yolo_nn.Model, 'models.yolo.Model'), (yolo_nn.Detect, 'models.yolo.Detect'),
        (common.Conv, 'models.common.Conv'), (common.RepConv, 'models.common.RepConv'),
        (common.SPPCSPC, 'models.common.SPPCSPC'), (common.MP, 'models.common.MP'),
        (common.Concat, 'models.common.Concat'),
    ]
    with torch.serialization.safe_globals(allowed):
        models = {p: torch.load(p, weights_only=True, map_location='cpu') for p in (sam, yolo)}

    def verified_model(path, *args, **kwargs):
        return models.pop(Path(path))

    # Keep upstream model construction and fusing, not its unsafe torch.load.
    params = FastSAMParams(device='cpu', weights_path=str(sam), yolo_weights_path=str(yolo),
                           clip=False)  # same CLIP on the same crops, batched below
    with patch.object(torch, 'load', verified_model):
        detector = FastSAMWrapper.from_params(params, camera)
    detector.model = _checked_prediction(detector.model)
    return detector


def _encoder(weights, device):
    import torch
    from safetensors import safe_open
    from clip.clip import _transform
    from clip.model import VisionTransformer

    path = weights / 'open_clip_model.safetensors'
    _check(path)
    # OpenAI ViT-L/14, exactly the image tower used by clip.load('ViT-L/14').
    with torch.device('meta'):
        visual = VisionTransformer(input_resolution=224, patch_size=14, width=1024,
                                   layers=24, heads=16, output_dim=768)
    with safe_open(path, framework='pt') as model:
        state = {k.removeprefix('visual.'): model.get_tensor(k)
                 for k in model.keys() if k.startswith('visual.')}
        visual.load_state_dict(state, strict=True, assign=True)
    return visual.eval().to(device), _transform(224)


def _encode(observations, bgr, encoder, device):
    import cv2
    import torch
    from PIL import Image
    from roman.map.fastsam_wrapper import mask_bounding_box

    visual, preprocess = encoder
    for start in range(0, len(observations), 16):
        batch = observations[start:start+16]
        crops = []
        for obs in batch:
            x0, y0, x1, y1 = mask_bounding_box(obs.mask.astype('uint8'))
            rgb = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
            crops.append(preprocess(Image.fromarray(rgb)))
        features = visual(torch.stack(crops).to(device)).cpu().numpy()
        for obs, feature in zip(batch, features, strict=True):
            obs.clip_embedding = feature


def _millimetres(depth):
    """ROMAN expects uint16 millimetres. Do not wrap far points into the room."""
    metres = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(np.rint(metres * 1000), 0, 65535).astype(np.uint16)


def _route(frames):
    robot = first = previous = K = None
    for frame in frames:
        stamp = int(frame['stamp_ns'])
        if first is None:
            robot, first, K = frame['robot_id'], stamp, np.asarray(frame['K'])
        if frame['robot_id'] != robot or not np.array_equal(K, frame['K']):
            raise ValueError('Mixed cameras or changed calibration within one drive')
        if previous is not None and stamp <= previous:
            raise ValueError('Capture timestamps must advance')
        previous = stamp
        image, depth = frame['rgb'], frame['depth']
        pose = np.asarray(frame['T_local_camera'])
        if (image.dtype != np.uint8 or image.shape != (480, 640, 3)
                or depth.shape != image.shape[:2] or K.shape != (3, 3)
                or pose.shape != (4, 4) or not np.isfinite(pose).all()):
            raise ValueError('Bad Kimera image, depth, camera or local pose')
        yield (stamp - first) * 1e-9, pose, image, _millimetres(depth), K
    if first is None:
        raise ValueError('Empty route')


def _same_captures(frames, stamps, index):
    """Match the *decoded* input digest from full_data.run, not just paths."""
    digest = sha256()
    count = 0
    for frame in frames:
        if count >= len(stamps) or frame['robot_id'] != index['name']:
            raise ValueError('Wrong route or extra capture')
        stamp = np.int64(stamps[count])
        if frame['stamp_ns'] != int(stamp-stamps[0])+1:
            raise ValueError('Camera and motion clocks differ')
        for value in (stamp, frame['rgb'], frame['depth'], frame['K'], frame['T_local_camera']):
            digest.update(value.tobytes())
        count += 1
        yield frame
    if count != len(stamps) or digest.hexdigest() != index['sha256']:
        raise ValueError('Decoded RGB-D or pose sequence differs from the common route')


def map_route(frames, weights, *, device='cpu', progress=False):
    """Return upstream ROMAN Segments; times in seconds from first retained capture.

    Input frames are full_data.stream's registered RGB-D and local poses, not
    the separate raw colour/depth streams and VIO used by ROMAN's ROS reader.
    No subsampling, shared map, GT, or other route enters the frontend.
    """
    import torch
    from robotdatapy.camera import CameraParams
    from robotdatapy.transform import T_RDFFLU
    from roman.map.mapper import Mapper
    from roman.params.mapper_params import MapperParams

    mapper = None
    seen = 0
    with torch.inference_mode():
        for n, (t, pose, bgr, depth, K) in enumerate(_route(frames), start=1):
            if mapper is None:
                camera = CameraParams(K=K, width=bgr.shape[1], height=bgr.shape[0])
                mapper = Mapper(MapperParams(), camera)
                mapper.set_T_camera_flu(T_RDFFLU)
                detector = _wrapper(Path(weights), camera)
                encoder = _encoder(Path(weights), device)
                started = perf_counter()
            observations = detector.run(t, pose, bgr, depth_data=depth)
            # Match ROMANMapRunner.update_segment_track, including empty views.
            if observations:
                _encode(observations, bgr, encoder, device)
                mapper.update(t, pose, observations)
                seen += len(observations)
            else:
                mapper.poses_flu_history.append(pose @ T_RDFFLU)
                mapper.times_history.append(t)
            if progress and (n == 1 or n % 50 == 0):
                print(f'{n} frames, {seen} observations, '
                      f'{n / (perf_counter()-started):.2f} frames/s', flush=True)
    return mapper.get_segment_map()


def save_segments(path, segments, **metadata):
    """Flat, non-pickle ROMAN descriptors + exact points in route coordinates."""
    fields = ('first_seen', 'last_seen', 'volume', 'linearity', 'planarity', 'scattering')
    arrays = {key: np.asarray([getattr(s, key) for s in segments], dtype=np.float64)
              for key in fields}
    arrays['id'] = np.asarray([s.id for s in segments], dtype=np.int64)
    for key, width in [('center', 3), ('extent', 3), ('semantic_descriptor', 768)]:
        arrays[key] = (np.vstack([np.asarray(getattr(s, key)).reshape(width) for s in segments])
                       if segments else np.empty((0, width)))
    arrays['points'] = np.vstack([s.points for s in segments]) if segments else np.empty((0, 3))
    arrays['offsets'] = np.cumsum([0] + [len(s.points) for s in segments], dtype=np.int64)
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise ValueError('Non-finite segment feature')
    if any(np.asarray(v).dtype.hasobject for v in metadata.values()):
        raise ValueError('Refusing to pickle metadata')
    with Path(path).open('xb') as f:
        np.savez_compressed(f, **arrays, **metadata)


def load_segments(path):
    """Read the numeric rows without importing neural network dependencies."""
    with np.load(path, allow_pickle=False) as archive:
        points, offsets = archive['points'], archive['offsets']
        attributes = ('id', 'first_seen', 'last_seen', 'volume', 'linearity', 'planarity',
                      'scattering', 'center', 'extent', 'semantic_descriptor')
        columns = {key: archive[key] for key in attributes}
    return [SimpleNamespace(points=points[lo:hi], **{k: v[i] for k, v in columns.items()})
            for i, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:]))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path)
    parser.add_argument('root', type=Path)
    parser.add_argument('name')
    parser.add_argument('weights', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', choices=('cpu', 'mps', 'cuda'), default='cpu')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists')

    from full_data import file_hash, stream
    manifest_path = args.raw / args.name / 'manifest.json'
    manifest = json.loads(manifest_path.read_bytes())
    if manifest['owner'] != args.name or manifest['hz'] != 6:
        parser.error('Unexpected sensor archive')
    motion = args.root / args.name / 'motion.npz'
    index = json.loads((motion.parent / 'index.json').read_bytes())
    motion_hash = file_hash(motion)
    manifest_hash = file_hash(manifest_path)
    if (index['name'] != args.name or index['motion_hash'] != motion_hash
            or index['diagnostic']['raw_manifest'] != manifest_hash):
        parser.error('Motion or raw manifest differs from the common route')
    with np.load(motion, allow_pickle=False) as rows:
        stamps, trajectory = rows['t_ns'], rows['T_local_camera']
    if (not np.array_equal(stamps, index['stamps']) or len(stamps) != index['samples']
            or trajectory.shape != (len(stamps), 4, 4)):
        parser.error('Unexpected motion timestamps or trajectory shape')
    frames = _same_captures(stream(args.raw, args.name, manifest, stamps, trajectory),
                            stamps, index)
    started = perf_counter()
    segments = map_route(frames, args.weights, device=args.device, progress=True)
    save_segments(args.output, segments, owner=args.name, frames=len(stamps),
                  origin_ns=stamps[0], device=args.device, motion_sha256=motion_hash,
                  manifest_sha256=manifest_hash, input_sha256=index['sha256'])
    print(f'{args.name}: {len(segments)} segments from {len(stamps)} captures in '
          f'{perf_counter()-started:.1f} s', flush=True)


if __name__ == '__main__':
    main()
