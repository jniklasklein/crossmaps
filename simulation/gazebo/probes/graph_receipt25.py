"""E25: recover ROS1 bag-time availability of the sensor-only motion observations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
import json
from pathlib import Path
from struct import unpack
import time

import numpy as np

from full_extract import EXPECTED, GrowingBag, NAMES, chunks
from graph_motion25 import save, sensors
from kimera_extract import INFO
from kimera_stream import _block, _decoded, _fields, _stamp, _uint
from paired_prepare import ORDER
from roman_adapter import stamp


def receipt_stream(bag, owner, workers):
    connections = {}
    prefix = f'/{owner}/'
    for k, buf in enumerate(_decoded(chunks(bag, EXPECTED[owner][2]), workers)):
        if k % 2000 == 0:
            print(owner, k, '/', EXPECTED[owner][2], 'chunks', int(time.time()), flush=True)
        g = BytesIO(buf)
        while g.tell() < len(buf):
            h, raw = _fields(_block(g)), _block(g)
            conn = _uint(h['conn'])
            if h['op'] == b'\x07':
                topic = h['topic'].decode()
                if not topic.startswith(prefix):
                    raise ValueError('Different drive')
                connections[conn] = NAMES.get(topic[len(prefix):])
            elif h['op'] == b'\x02':
                key = connections[conn]
                if key is not None:
                    yield key, stamp(raw), _stamp(*unpack('<II', h['time']))
            else:
                raise ValueError('Invalid record')
    if not set(NAMES.values()).issubset(connections.values()):
        raise ValueError('Missing sensor')


def scan(args):
    job, source, name, workers = args
    target = job/'receipts_raw'/(name+'.npz')
    manifest = json.loads((job/'raw'/name/'manifest.json').read_bytes())
    path = source/(name+'.bag')
    channels = {v: [] for v in NAMES.values()}
    with path.open('rb') as f:
        bag = GrowingBag(path, f, EXPECTED[name][0], 30)
        for key, header, receipt in receipt_stream(bag, name, workers):
            channels[key].append((header, receipt))
        if bag.digest.hexdigest() != manifest['bag_sha256']:
            raise ValueError('Different bag digest')
    save(target, bag_sha256=manifest['bag_sha256'], **{
        k: np.asarray(v, dtype=np.int64) for k, v in channels.items()})
    print('Recovered', name, flush=True)


def fifo(rows):
    """Preserve topic order; a later recorded packet cannot overtake its predecessor."""
    if len(rows) == 0:
        raise ValueError('Missing topic')
    if np.any(np.diff(rows[:, 0]) <= 0):
        raise ValueError('Topic header inversion or duplicate; cannot certify FIFO')
    return rows[:, 0], np.maximum.accumulate(rows[:, 1])


def clock(channels):
    """Rebuild the release clock entirely from sensor headers and record times.

    Use the bag recorder's per-topic stream for wheel and IMU. Camera
    headers can arrive out of order. No future clock-rate fit is used.
    """
    pairs = received_pairs(channels)
    imu, r_imu = fifo(channels['imu'])
    wheel, r_wheel = fifo(channels['odom'])
    stamps = pairs[:, 0]
    # Repeat graph_motion25.nominal's exact arithmetic: archived motion epochs
    # are float64, while the paired image stamps remain int64.
    origin = int(stamps[0])
    s = (stamps-origin)*1e-9
    u = (wheel.astype(float)-origin)*1e-9
    t = (imu.astype(float)-origin)*1e-9
    hi = np.searchsorted(t, s)
    hi_w = np.searchsorted(u, t[np.minimum(hi, len(t)-1)])
    keep = (s >= max(u[0], t[0])) & (hi < len(t)) & (hi_w < len(u))
    if not keep.any():
        raise ValueError('No fully bracketed exposure')
    i, j = hi[keep], hi_w[keep]
    selected = pairs[keep]
    stamps = stamps[keep]
    nominal_ns = np.maximum(stamps, wheel[j].astype(float).astype(np.int64)+256)
    # First CameraInfo messages in the original extraction supply fixed
    # calibration; do not require new intrinsics for every image.
    info = np.array([channels[key][0, 1] for key in INFO])
    inputs = np.column_stack((selected[:, 1:3], r_imu[i], r_wheel[j]))
    origin_ns = inputs[0, :2].max()
    required_ns = np.maximum(np.maximum(inputs.max(axis=1), info.max()), selected[:, 3])
    # max(required[i], release[i-1]+1) gives deterministic order at ties.
    ticks = np.arange(len(stamps), dtype=np.int64)
    receipt_ns = np.maximum.accumulate(required_ns-ticks)+ticks
    elapsed = receipt_ns-origin_ns
    return dict(t_ns=stamps, release_ns=stamps[0]+elapsed, elapsed_ns=elapsed,
                origin_ns=origin_ns, receipt_ns=receipt_ns, info_ns=info,
                input_ns=inputs, ready_ns=selected[:, 3], imu_ns=imu[i], wheel_ns=wheel[j],
                nominal_ns=nominal_ns)


def received_pairs(channels):
    """Streaming RGB-D reconciliation. Only already-seen packets start timers."""
    rgb, z = channels['rgb'], channels['z']
    t0 = rgb[np.argmin(rgb[:, 1]), 0]
    bins = {}
    events = [(r, image, t) for image, rows in enumerate((rgb, z)) for t, r in rows]
    for r, image, t in sorted(events):
        if t < t0:
            continue
        idx = (t-t0)*6//1_000_000_000
        pending, chosen, ready = bins.get(idx, ({}, None, None))
        if chosen is not None and r > ready:
            continue
        pair = pending.setdefault(t, [None, None])
        if pair[image] is not None:
            raise ValueError('Duplicate camera sample')
        pair[image] = r
        if None not in pair and (chosen is None or t < chosen):
            chosen = t
        if chosen is not None:
            # An earlier unresolved header could still acquire its counterpart.
            # Wait up to 250ms from that header's first packet, not the next bin.
            ready = r
            for stamp_ns, times in pending.items():
                if stamp_ns < chosen:
                    ready = max(ready, max(v for v in times if v is not None)+250_000_000)
        bins[idx] = pending, chosen, ready
    return np.array([[t, *pending[t], ready] for _, (pending, t, ready) in sorted(bins.items())
                     if t is not None], dtype=np.int64)


def immediate_differences(channels, stamps):
    """Audit only. Would accepting the first complete pair, without a timer, differ?"""
    rgb, z = channels['rgb'], channels['z']
    paired, ir, iz = np.intersect1d(rgb[:, 0], z[:, 0], return_indices=True)
    order = np.argsort(np.maximum(rgb[ir, 1], z[iz, 1]), kind='stable')
    bins = (paired[order]-rgb[np.argmin(rgb[:, 1]), 0])*6//1_000_000_000
    chosen = order[np.unique(bins, return_index=True)[1]]
    return np.count_nonzero(paired[chosen] != stamps)


def check_prefix(channels, result):
    """Replay only the recorded prefix up through a midpoint release."""
    k = len(result['t_ns'])//2
    limit = result['receipt_ns'][k]
    prefix = clock({key: rows[rows[:, 1] <= limit] for key, rows in channels.items()})
    for key in ('t_ns', 'elapsed_ns', 'release_ns', 'input_ns', 'receipt_ns'):
        if not np.array_equal(prefix[key][:k+1], result[key][:k+1]):
            raise ValueError(f'Prefix mismatch: {key}')


def derive(job, name):
    """Bind the bag's receipt table to the sealed raw inputs and motion."""
    path = job/'receipts_raw'/(name+'.npz')
    manifest, stamps, wheel, imu = sensors(job/'raw'/name, name)
    with np.load(path, allow_pickle=False) as archive:
        if archive['bag_sha256'].item() != manifest['bag_sha256']:
            raise ValueError('Different sensor recording')
        streams = {key: archive[key] for key in NAMES.values()}
    for key, data in [('odom', wheel), ('imu', imu)]:
        header, _ = fifo(streams[key])
        if not np.array_equal(header.astype(float), data[:, 0]):
            raise ValueError('Motion samples do not correspond to recorded headers')
    result = clock(streams)
    with np.load(job/'motion'/(name+'.npz'), allow_pickle=False) as motion:
        if (not np.array_equal(result['t_ns'], motion['t_ns']) or
                not np.array_equal(result['nominal_ns'], motion['release_ns'])):
            raise ValueError('Different motion clock')
    bins = (stamps-manifest['t0'])*6//1_000_000_000
    if not np.array_equal(bins, np.arange(len(stamps))):
        raise ValueError('Cannot certify an interior empty bin without an explicit timeout')
    if not np.array_equal(received_pairs(streams)[:, 0], stamps):
        raise ValueError('Different first RGB-D pair per bin in recorded arrival order')
    check_prefix(streams, result)
    result['bag_sha256'] = manifest['bag_sha256']
    target = job/'receipt'/(name+'.npz')
    if target.exists():
        with np.load(target, allow_pickle=False) as data:
            if not all(np.array_equal(v, data[k]) for k, v in result.items()):
                raise ValueError('Changed receipt evidence')
    else:
        save(target, **result)
    lag = (result['release_ns']-result['nominal_ns'])*1e-6
    print('Verified', name, len(lag), 'different without timer',
          immediate_differences(streams, stamps), 'vs header clock, ms',
          np.percentile(lag, [0, 50, 95, 100]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path)
    parser.add_argument('--bags', type=Path)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--decoders', type=int, default=2)
    parser.add_argument('--ready', action='store_true',
                        help='Generate only missing clocks with already sealed receipt tables')
    args = parser.parse_args()
    if args.bags is not None:
        tasks = [(args.job, args.bags, n, args.decoders) for n in ORDER
                 if not (args.job/'receipts_raw'/(n+'.npz')).exists()]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(scan, tasks))
    for name in ORDER:
        if args.ready and (not (args.job/'receipts_raw'/(name+'.npz')).exists() or
                           (args.job/'receipt'/(name+'.npz')).exists()):
            continue
        derive(args.job, name)


if __name__ == '__main__':
    main()
