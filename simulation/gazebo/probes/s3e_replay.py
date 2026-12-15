"""E9. Frozen E8 decisions on S3E stereo + IMU observations, without truth.

Use sensor timestamp order, breaking ties by rover. Keep one unbroken local
odometry epoch per rover. The E8 archive needs an exact transitive 4 m
neighborhood relation; thin by pose alone, never by image, fit or outcome.
This is an offline decision replay, not an accuracy or a network benchmark.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np

import terminal_eval as ev
import terminal_active_replay as e8
import terminal_sparse as sparse
from annex_score import opaque, surfaces
from terminal_data import FLEET


def load(folder, features=True):
    """Load the estimator stream only. Bind feature packets to capture bytes."""
    frames = []
    paths = sorted((folder / 'captures').glob('*.npz'))
    if not paths or (features and {p.name for p in paths} != {
            p.name for p in (folder / 'features').glob('*.npz')}):
        raise ValueError('Missing captures or mismatched feature inventory')
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            rgb, depth, K = data['rgb'], data['depth'], data['K']
            robot, stamp = data['robot'].item(), data['stamp_ns'].item()
            epoch = data['epoch'].item()
            pose = ev.rigid(data['T_local_camera'])
            if (robot not in FLEET[:3] or type(stamp) is not int or stamp <= 0
                    or type(epoch) is not int or epoch != data['block'].item()
                    or depth.ndim != 2 or depth.dtype != np.float32
                    or rgb.shape != (*depth.shape, 3) or rgb.dtype != np.uint8
                    or K.shape != (3, 3) or not np.isfinite(K).all()
                    or min(K[0, 0], K[1, 1]) <= 0):
                raise ValueError('Malformed S3E capture: '+path.name)
        session = f's3e-{robot}-{epoch}'
        frame = dict(id=path.stem, robot_id=robot, stamp_ns=stamp, epoch=epoch,
                     source_id=robot+':'+session, session_id=session,
                     rgb=cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), depth=depth,
                     K=K, calibration_id=opaque(K.tolist()), T_local_camera=pose,
                     input_sha256=ev.sha(path))
        if features:
            packet = folder / 'features' / path.name
            with np.load(packet, allow_pickle=False) as data:
                meta = json.loads(data['metadata'].item())
                desc = data['global_descriptor']
                if (meta['id'] != path.stem or robot != meta['robot_id']
                        or meta['input_sha256'] != frame['input_sha256']
                        or desc.shape != (384,) or not np.isfinite(desc).all()
                        or np.linalg.norm(desc) == 0):
                    raise ValueError('Wrong descriptor or capture: '+path.name)
                frame.update(global_descriptor=desc, feature_space_id=meta['feature_space_id'],
                             surfaces=surfaces(meta, data, robot, epoch), feature_sha256=ev.sha(packet))
        frames.append(frame)
    if features and len({f['feature_space_id'] for f in frames}) != 1:
        raise ValueError('Mixed encoders')
    if len({(f['robot_id'],f['stamp_ns']) for f in frames}) != len(frames):
        raise ValueError('Duplicate camera sample')
    frames.sort(key=lambda f:(f['stamp_ns'], f['robot_id']))
    for f in frames:
        f['arrival_s'] = (f['stamp_ns'] - frames[0]['stamp_ns']) * 1e-9
    return frames


def survey(frames):
    """Preserve E8 cliques exactly. Do not quantize a continuous trajectory."""
    counts = defaultdict(Counter)
    for f in frames:
        counts[f['robot_id']][f['epoch']] += 1
    # Most retained captures; ties go to the earlier epoch.
    chosen = {r:c.most_common(1)[0][0] for r,c in counts.items()}
    blocks = defaultdict(list)
    excluded = defaultdict(Counter)
    kept = []
    for frame in frames:
        r = frame['robot_id']
        if frame['epoch'] != chosen[r]:
            excluded[r]['other_epoch'] += 1
            continue
        x = frame['T_local_camera'][:3,3]
        close = [[np.linalg.norm(x-y) < sparse.RADIUS_M for y in block] for block in blocks[r]]
        touching = [i for i, mask in enumerate(close) if any(mask)]
        if not touching:
            blocks[r].append([x])
        elif len(touching) == 1 and all(close[touching[0]]):
            blocks[r][touching[0]].append(x)
        else:
            excluded[r]['nontransitive'] += 1
            continue
        kept.append(frame)
    stats = {r:dict(epoch=chosen[r], total=sum(counts[r].values()),
                    epochs=len(counts[r]), excluded=dict(excluded[r]),
                    visits=list(map(len, blocks[r]))) for r in counts}
    return kept, stats


def adjacent(frames):
    last = {}
    for q,f in enumerate(frames):
        key = f['source_id']
        if key in last:
            yield q,last[key]
        last[key] = q


def verify(frames, pairs, workers):
    def fit(pair):
        q,t = pair
        return ev.geometry.verify_rgbd(frames[q], frames[t], **ev.VERIFY)
    pairs = list(pairs)
    with ThreadPoolExecutor(workers) as pool:
        return dict(zip(pairs, pool.map(fit, pairs)))


def diagnostics(grid, order):
    failed = [grid[p] for p in order if not grid[p]['ok']]
    return dict(checks=len(order), verified=len(order)-len(failed),
                rejected=Counter(f['reason'] for f in failed),
                rejected_stage=Counter(f.get('verification_stage','unknown') for f in failed))


def certificates(frames, grid):
    """E6 bank construction for actual measured poses (no added drift)."""
    keyed = {(frames[q]['id'],frames[t]['id']):grid[q,t] for q,t in sorted(grid)
             if grid[q,t]['ok']}
    veto = ev.context(frames, keyed) if keyed else {}
    ids = {f['id']:i for i,f in enumerate(frames)}
    rovers = [FLEET.index(f['robot_id']) for f in frames]
    lanes = defaultdict(dict)
    for (q,t),fit in keyed.items():
        lanes[rovers[ids[q]],rovers[ids[t]]][q,t] = fit
    records, edges = [], []
    for (u,v),bank in lanes.items():
        views = [f for f,r in zip(frames,rovers) if r in (u,v)]
        for a,b,success,_ in ev.episodes(views, ev.CONFIG, bank):
            if not success:
                continue
            # The two peer views of a single query can be scheduled in
            # either order. The second verification supplies the transform.
            orders = [(a,b)]
            if a[0] == b[0]:
                reverse, = ev.episodes(views, ev.CONFIG, {p:bank[p] for p in (b,a)})
                if not reverse[2]:
                    raise ValueError('Asymmetric confirmation')
                orders.append((b,a))
            for first,last in orders:
                indices = tuple(ids[k] for k in first+last)
                q,t = indices[2:]
                T = (frames[t]['T_local_camera'] @ bank[last]['T_target_source']
                     @ np.linalg.inv(frames[q]['T_local_camera']))
                guards = [g for g in ('depth','scene') if veto[first][g] or veto[last][g]]
                records.append((indices,T,guards))
                edge = sparse.Edge(u,v,indices,T)
                edges.append(sparse.Edge.decode(edge.packet()))
    return records, edges, {(ids[q],ids[t]):row for (q,t),row in veto.items()}


def possible_requests(menu, directory, order):
    """Expand only pairs E8 can ask for, including its bundle ablation."""
    for offers in menu.values():
        for _,(q,t),_ in offers.values():
            for i in directory.members[directory.visits[q]]:
                if i > t and (i,t) not in order:
                    yield i,t


def _fit_rows(grid, dino, veto):
    keep = ('ok','reason','verification_stage','visual_matches','depth_correspondences',
            'fit_matches','holdout_matches','source_matches_with_depth','target_matches_with_depth',
            'ransac_inliers','inliers','rmse','overlap','matcher')
    for pair,fit in grid.items():
        row = dict(pair=pair, dino=float(dino[pair]))
        row.update({name:fit[name] for name in keep if name in fit})
        if fit['ok']:
            row.update(T_target_source=fit['T_target_source'], veto=veto[pair])
        yield row


def decisions(frames, workers):
    if len({f['robot_id'] for f in frames}) < 2:
        raise ValueError('Need two independent rover streams')
    visits = sparse.clusters(frames)
    dino = e8.similarity([f['global_descriptor'] for f in frames])
    directory = e8.Directory(frames, visits, dino, e8.material_score(frames, dino))
    ids = {f['id']:i for i,f in enumerate(frames)}
    schedule = {(ids[q],ids[t]):n for n,(q,t) in enumerate(ev.jobs(frames))}
    arms = dict(full=schedule, cold=e8.cold_start(schedule,directory.robots,visits))
    grid = verify(frames, schedule, workers)
    print(f"{len(grid)} cross-rover checks, {sum(int(x['ok']) for x in grid.values())} fits", flush=True)
    records, edges, veto = certificates(frames,grid)
    states = {name:e8.compile_round(records,edges,order,visits) for name,order in arms.items()}
    supports = e8.supports(edges,{k:v[1] for k,v in states.items()}, visits, frames)
    allowed = set(range(len(frames)))

    def read(pair):
        fit = grid[pair]
        return fit['T_target_source'] if fit['ok'] else None

    # Nominate extra checks before any new pixels become available. Extra
    # fits are cached for efficiency; E8 sees only its own ordered checks.
    additional = set()
    menus, base = {}, {}
    for key,order in arms.items():
        base[key] = e8.first(supports[key]['uncertain'], edges, order)
        checked = {p:read(p) for p in order if grid[p]['ok']}
        _, menu = e8.candidates(directory, allowed, order, *states[key],
                                edges, base[key], checked, key=='cold')
        menus[key] = menu
        additional.update(possible_requests(menu, directory, order))
    if additional - grid.keys():
        grid.update(verify(frames, sorted(additional-grid.keys()), workers))
        records, edges, veto = certificates(frames, grid)
        # Reindex the original edges only; E7 sees no extra checks.
        states = {name:e8.compile_round(records,edges,order,visits) for name,order in arms.items()}
        supports = e8.supports(edges,{k:v[1] for k,v in states.items()}, visits, frames)
    witness = e8.Witness(frames)
    payloads = {t for menu in menus.values() for offer in menu.values() for _,(_,t),_ in offer.values()}
    sizes = {t:len(e8._encode_evidence(frames[t])) for t in payloads}
    results = {}
    for key,order in arms.items():
        initial = states[key]
        baseline = e8.first(supports[key]['uncertain'],edges,order)
        picks,costs = e8.decision(directory,allowed,order,initial,edges,baseline,
                                  read,records,witness,sizes,key=='cold')
        groups = sparse.filter_records(records, order)
        areas = {e8.endpoints(p,visits) for p in order}
        rivals = [directory.rivals(a,directory.members) for a in areas]
        results[key] = dict(
            **diagnostics(grid,order), order=list(order),
            visit_pairs=len(areas), distinctive_dino=sum(bool(e8.unique(*v[0])) for v in rivals),
            distinctive_colour=sum(bool(e8.unique(*v[1])) for v in rivals),
            certificates={name:len(valid) for name,valid in groups.items()},
            blocked=len(initial[0]), coherent=len(initial[1]),
            independent=sum(e8.independent(edges[i],visits) for i in initial[1]),
            requests={arm:[(seed,pair) for m in menus[key].values()
                           for seed,pair,_ in [m[arm]]] for arm in ('passive','active')},
            picks={name:[edges[i].frames for i in sorted(ids.values())] for name,ids in picks.items()},
            costs={name:dict(zip(e8.FIELDS[2:],cost)) for name,cost in costs.items() if any(cost)})
    output = dict(order=[f['id'] for f in frames], visits=visits, results=results,
                  fits=list(_fit_rows(grid,dino,veto)))
    return output, {(frames[q]['id'],frames[t]['id']):v for (q,t),v in grid.items()}


def _depth_masks(f, pixels):
    """Audit the original 3x3 geometric correspondence guard, without relaxing it."""
    depth = f['depth']
    h,w = depth.shape
    x,y = np.rint(pixels).astype(int).T
    inside = (x>0) & (x<w-1) & (y>0) & (y<h-1)
    window = np.lib.stride_tricks.sliding_window_view(depth, (3,3))
    patch = window[np.clip(y-1,0,h-3), np.clip(x-1,0,w-3)].reshape(len(pixels),9)
    present = np.isfinite(patch) & (patch>0)
    in_range = present & (patch>.15) & (patch<8)
    stable = ev.geometry._backproject_pixels(pixels,depth,f['K'])[1]
    return inside & (present.sum(1)>=5), inside & (in_range.sum(1)>=5), stable


def depth_audit(frames, order, grid, workers):
    """Post-decision diagnostic on up to 96 random scheduled pairs.

    Rebuild the verifier's winning matcher family and exact training partition.
    Three counts are nested: both endpoints with depth, in range, also
    locally continuous. Do not mix holdout pixels or one-sided PnP support in.
    """
    from collab_pnp import reprojection_partition
    from collab_visual_matches import visual_matches
    data = {f['id']:f for f in frames}
    seed = 20261215
    sample = np.random.default_rng(seed).choice(len(order), min(96,len(order)), replace=False)

    def examine(pair):
        fit = grid[pair]
        a,b = sorted((data[k] for k in pair),key=ev.geometry._capture_key)
        matcher = ev.geometry._orb_matches if fit['matcher'].startswith('orb_') else visual_matches
        x,y,_ = matcher(a,b)
        train,_ = reprojection_partition(a,b,x,y)
        if len(train) != fit['fit_matches']:
            raise ValueError('Different partition in post hoc depth audit')
        counts = [int((p&q).sum()) for p,q in zip(_depth_masks(a,x[train]),_depth_masks(b,y[train]))]
        if len(train) >= ev.VERIFY['min_inliers'] and counts[2] != fit['depth_correspondences']:
            raise ValueError('Depth diagnostic differs from verifier')
        return dict(pair=pair,train=len(train),present=counts[0],in_range=counts[1],stable=counts[2])

    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(examine, [order[i] for i in sorted(sample)]))
    totals = {k:sum(r[k] for r in rows) for k in ('train','present','in_range','stable')}
    return dict(seed=seed, totals=totals, sample=rows)


def all_observations(frames, cache, workers):
    """Top-two retrieval and fits only. No vote can cross an epoch reset.

    Applied after archiving the primary decisions. The free-standing checks
    do not need a common local pose frame and include every extracted view.
    """
    ids = {f['id']:i for i,f in enumerate(frames)}
    order = ev.jobs(frames)
    missing = [(ids[q],ids[t]) for q,t in order if (q,t) not in cache]
    measured = verify(frames,missing,workers) if missing else {}
    grid = dict(cache)
    for (q,t),fit in measured.items():
        grid[frames[q]['id'],frames[t]['id']] = fit
    dino = e8.similarity([f['global_descriptor'] for f in frames])
    pairs = []
    for q,t in order:
        fit = grid[q,t]
        row = dict(pair=[q,t], ok=fit['ok'], reason=fit['reason'], dino=float(dino[ids[q],ids[t]]))
        if fit['ok']:
            row['T_target_source'] = fit['T_target_source']
        pairs.append(row)
    return dict(**diagnostics(grid,order), pairs=pairs,
                depth_audit=depth_audit(frames, order, grid, workers))


def local_control(frames, control):
    """Agreement with the same sensors' odometry, NOT external truth."""
    for (q,t),fit in control.items():
        a,b = frames[q],frames[t]
        row = dict(pair=[a['id'],b['id']], dt_s=a['arrival_s']-b['arrival_s'],
                   ok=fit['ok'], reason=fit['reason'])
        if fit['ok']:
            relative = np.linalg.inv(b['T_local_camera']) @ a['T_local_camera']
            distance,angle = ev.geometry.pose_delta(relative, fit['T_target_source'])
            row.update(rmse_m=fit['rmse'], delta_m=distance, delta_deg=np.degrees(angle))
        yield row


def replay(frames, workers=4, geometry_only=False):
    with ev.worker_settings(len(frames)):
        # Local adjacent controls are disjoint from the inter-rover grid.
        control = verify(frames,adjacent(frames),workers)
        local = {}
        for robot in sorted({f['robot_id'] for f in frames}):
            pairs = [p for p in control if frames[p[0]]['robot_id'] == robot]
            local[robot] = diagnostics(control,pairs)
        report = dict(local=local, local_pairs=list(local_control(frames, control)))
        if not geometry_only:
            selected,report['selection'] = survey(frames)
            primary,cache = decisions(selected, workers)
            report.update(primary)
            report['all_observations'] = all_observations(frames, cache, workers)
    return ev.plain(report)


def policy():
    hashes = ev.policy()
    here = Path(__file__).resolve().parent
    for name in ('context','terminal','sparse','uncertainty','active'):
        manifest = here.parent / 'baselines' / f'object-guided-{name}-20261215' / 'sources.sha256'
        for line in manifest.read_text().splitlines():
            expected, path = line.split()
            if path.endswith('.py') and ('/probes/terminal_' in path or
                    Path(path).stem in ('collab_retrieval_exchange','collab_witness_search','collab_material_evidence')):
                hashes[path] = ev.sha(ev.APP.parent/path)
                if hashes[path] != expected:
                    raise ValueError('Frozen verifier changed: '+path)
    hashes['s3e_replay.py'] = ev.sha(Path(__file__))
    return hashes


def run(folder, out, workers=4, geometry_only=False):
    if out.exists():
        raise FileExistsError(out)
    frozen = policy()
    frames = load(folder, features=not geometry_only)
    print(len(frames),'observations loaded',flush=True)
    result = replay(frames, workers, geometry_only)
    if frozen != policy():
        raise ValueError('Verifier changed during replay')
    packet = dict(scope=__doc__, config=ev.CONFIG, verifier=ev.VERIFY, code=frozen,
                  inputs={f['id']:{k:f[k] for k in ('robot_id','stamp_ns','epoch',
                          'input_sha256','feature_sha256') if k in f} for f in frames},
                  **result)
    with out.open('x') as stream:
        json.dump(packet,stream,allow_nan=False,separators=(',',':'))
        stream.write('\n')
    print('Local',result['local'])
    if not geometry_only:
        print('All-observation checks',result['all_observations']['checks'],
              'verified',result['all_observations']['verified'])
        for name,row in result['results'].items():
            print(name,row['verified'],row['certificates'],row['picks'],row['rejected_stage'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--geometry-only',action='store_true',help='Only adjacent local RGB-D controls')
    run(**vars(parser.parse_args()))
