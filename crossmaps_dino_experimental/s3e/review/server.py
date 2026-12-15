"""Loopback S3E review server for prepared benchmark directories."""
import argparse
import bisect
import hashlib
import json
import math
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
from collections import defaultdict
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
from rosbags.typesys import Stores, get_typestore

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0,str(PROJECT))
import reports
from fleet import ROVERS, FULL_WINDOW
from collab_backend import validate_config
from collab_config import load_config
STORE = get_typestore(Stores.ROS2_HUMBLE)
MSG = 'sensor_msgs/msg/CompressedImage'


def read(path):
    return json.loads(path.read_text())


class Recording:
    def __init__(self, path):
        self.path = path.resolve()
        self.manifest = self.path/'cache/manifest.json'
        self.digest = hashlib.sha256(self.manifest.read_bytes()).hexdigest()
        manifest = read(self.manifest)
        self.rows = sorted(manifest['observations'], key=lambda r: r['stamp_ns'])
        self.by_robot = defaultdict(list)
        for row in self.rows:
            self.by_robot[row['robot_id']].append(row)
        self.origin = self.rows[0]['stamp_ns']
        self.end = math.ceil((self.rows[-1]['stamp_ns']-self.origin)/1e6)+1
        self.previews=manifest.get('raw_previews',False)
        self.bag = None if self.previews else next((self.path/'input').glob('*.db3'))
        self.raw = defaultdict(list)
        if not self.previews:
            with sqlite3.connect(self.bag.as_uri()+'?mode=ro', uri=True) as db:
                for robot, meta in manifest['robots'].items():
                    for side, topic in zip(('left', 'right'), meta['topics']):
                        for idx, data in db.execute('select m.id,m.data from messages m join topics t on m.topic_id=t.id where t.name=? order by m.id', (topic,)):
                            msg = STORE.deserialize_cdr(data, MSG)
                            t = msg.header.stamp
                            self.raw[robot, side].append((t.sec*10**9+t.nanosec,idx))
                        self.raw[robot, side].sort()
        refs = read(self.path/'input/references.json')
        self.frames = {}
        for robot, rows in self.by_robot.items():
            xyz = np.asarray([np.asarray(r['T_local_camera'])[:3,3] for r in rows])
            times = np.asarray([r['stamp_ns']/1e9 for r in rows])
            truth = [None] * len(times)
            try:
                from s3e.score import associate
                gt = np.loadtxt(self.path/'input'/refs[robot]['path'], ndmin=2)
                valid, positions = associate(times, gt, 1.5)
                truth = [p.tolist() if ok else None for ok,p in zip(valid,positions)]
            except ValueError:
                pass  # Endpoint-only or unassociated references cannot score this slice.
            self.frames[robot] = [dict(t=(r['stamp_ns']-self.origin)/1e6,stamp=str(r['stamp_ns']),
                                       xyz=xyz[i].tolist(),gt=truth[i])
                                  for i,r in enumerate(rows)]

    @lru_cache(maxsize=48)
    def image(self, robot, idx, kind):
        row = self.by_robot[robot][idx]
        if kind in ('left','right'):
            if self.previews:
                image=self.path/'cache'/row['image']
                return 'image/jpeg',image.with_name(str(row['stamp_ns'])+'-raw-'+kind+'.jpg').read_bytes()
            pairs = self.raw[robot, kind]
            i = bisect.bisect_left(pairs,(row['stamp_ns'],0))
            stamp, key = min(pairs[max(0,i-1):i+1], key=lambda v:abs(v[0]-row['stamp_ns']))
            if abs(stamp-row['stamp_ns'])>5000000:
                raise ValueError('No synchronized raw image')
            with sqlite3.connect(self.bag.as_uri()+'?mode=ro',uri=True) as db:
                blob = db.execute('select data from messages where id=?',(key,)).fetchone()[0]
            compressed = STORE.deserialize_cdr(blob, MSG).data
            return ('image/png' if bytes(compressed[:4])==b'\x89PNG' else 'image/jpeg',compressed.tobytes())
        if kind=='rectified':
            path=self.path/'cache'/row['image']
            return ('image/jpeg' if path.suffix=='.jpg' else 'image/png'),path.read_bytes()
        if kind!='depth':
            raise ValueError('Unknown view')
        z = cv2.imread(str(self.path/'cache'/row['depth']),-1)*row['depth_scale']
        heat=cv2.applyColorMap(np.uint8(np.clip(z/20,0,1)*255),cv2.COLORMAP_VIRIDIS)
        heat[z<=0]=0
        return 'image/jpeg',cv2.imencode('.jpg',heat)[1].tobytes()


@lru_cache(maxsize=24)
def result(folder):
    summary=read(folder/'summary.json')
    frames=read(folder/'trajectories.json')
    candidates=[json.loads(line) for line in (folder/'candidates.jsonl').read_text().splitlines()]
    return dict(summary=summary,metrics=read(folder/'metrics.json') if (folder/'metrics.json').exists() else None,
                frames=[dict(key=r['key'],robot=r['robot_id'],stamp=str(r['stamp_ns']),aligned=r['aligned'],
                             world_xy=[r['T_world_camera'][i][3] for i in (0,1)] if r['aligned'] else None) for r in frames],
                candidates=[dict(source=r['source'],target=r['target'],reason=r['reason'],score=r['score'],
                                 visual=r.get('verification',{}).get('visual_matches'),
                                 depth=r.get('verification',{}).get('depth_correspondences')) for r in candidates])


class Jobs:
    def __init__(self):
        self.lock=threading.Lock()
        self.active=None

    def request(self, recording, start, end, mode, launch, replay=""):
        if not (0<=start<end<=recording.end and mode in ('geometry','semantic')):
            raise ValueError('Invalid slice or method')
        key=f'{recording.digest[:16]}-{start}-{end}-{mode}'
        if replay:
            if not re.fullmatch(r"[a-f0-9]{32}", replay):
                raise ValueError("Invalid replay ID")
            key += "-replay-" + replay
        folder=args.output/key
        if not replay and start==0 and end==recording.end:
            full=recording.path/mode
            if (full/'provenance.json').exists() and read(full/'provenance.json')['manifest_sha256']==recording.digest:
                return dict(status='ready',**result(full))
        with self.lock:
            if (folder/'done').exists():
                return dict(status='ready',**result(folder/'run'))
            if self.active==key:
                f=folder/'run/timings.jsonl'
                return dict(status='running',processed=len(f.read_text().splitlines()) if f.exists() else 0)
            if launch:
                if self.active:
                    raise ValueError('Another slice is running. Try again after it completes.')
                self.active=key
                # A failed or interrupted run has evidence of its own. Preserve it for inspection.
                if folder.exists():
                    import time
                    folder.rename(folder.with_name(key+'-'+str(time.time_ns())))
                folder.mkdir(parents=True)
                threading.Thread(target=self.worker,args=(recording,start,end,mode,folder),daemon=True).start()
                return dict(status='running',processed=0)
            if (folder/'failure').exists():
                return dict(status='failed',message=(folder/'failure').read_text())
            return dict(status='new')

    def pair(self, rec):
        import uuid
        batch=args.output/('pair-'+uuid.uuid4().hex)
        with self.lock:
            if self.active:
                raise ValueError('Another evaluation is running')
            batch.mkdir(parents=True)
            self.active=batch.name
        def task():
            try:
                for mode in ('geometry','semantic'):
                    folder=args.output/(batch.name+'-'+mode)
                    folder.mkdir()
                    (batch/'status.json').write_text(json.dumps(dict(mode=mode,run=folder.name)))
                    self.worker(rec,0,rec.end,mode,folder,release=False)
                (batch/'done').touch()
            finally:
                with self.lock:self.active=None
        (batch/'input.txt').write_text(rec.digest)
        threading.Thread(target=task,daemon=True).start()
        return dict(message='Both methods queued on the same full recording.')

    def worker(self, rec,start,end,mode,folder,release=True):
        try:
            if rec.path.name==FULL_WINDOW:
                (folder/'odometry.json').write_text(json.dumps(reports.odometry(rec)))
            py=args.semantic_python if mode=='semantic' else sys.executable
            run=folder/'run'
            cmd=[py,str(PROJECT/'dataset_e2e.py'),'--manifest',str(rec.manifest),'--offset-s',str(start/1000),
                 '--duration-s',str((end-start)/1000),'--mode',mode,'--max-frames',str(len(rec.rows)),'--allow-auto-alignment','--output',str(run)]
            if rec.path.name==FULL_WINDOW and start==0 and end==rec.end:
                cmd.extend(['--full-bag','--config',str(HERE.parent/'three_rovers.json')])
            if args.dashboard_port:
                cmd.extend(['--dashboard-state', str(dashboard_file)])
            with (folder/'log.txt').open('w') as log:
                completed=subprocess.run(cmd,stdout=log,stderr=log)
                if completed.returncode and not ((run/'provenance.json').exists() and read(run/'summary.json').get('capacity_reason')):
                    completed.check_returncode()
                score=subprocess.run([py,str(HERE.parent/'score.py'),str(run),str(rec.path/'input/references.json')],stdout=log,stderr=log)
            if score.returncode and not any(word in (folder/'log.txt').read_text() for word in
                    ('Rigid alignment needs','Expected a dense','No valid reference association','could not convert string','columns changed')):
                raise RuntimeError('Ground-truth scoring failed')
            (folder/'done').touch()
        except Exception as exc:
            log=folder/'log.txt'
            (folder/'failure').write_text((log.read_text()[-700:] if log.exists() else '') or str(exc))
        finally:
            if release:
                with self.lock:self.active=None


@lru_cache(maxsize=3)
def open_recording(folder):
    return Recording(folder)


@lru_cache(maxsize=3)
def reference_track(path,robot,folder):
    import io
    from urllib.request import urlopen
    for suffix in ('.txt','.txt.gz'):
        local=folder/'input'/(robot+'_gt'+suffix)
        if local.exists():return np.loadtxt(local,ndmin=2)
    url=f'https://huggingface.co/datasets/PengYu-Team/S3E/resolve/main/{path}/{robot}_gt.txt'
    with urlopen(url,timeout=45) as response:
        return np.loadtxt(io.BytesIO(response.read()),ndmin=2)


window_lock=threading.Lock()
window_jobs={}


def running(folder):
    job = window_jobs.get(folder)
    if job is not None:
        return job.poll() is None
    marker = folder / 'worker.pid'
    if not marker.exists():
        return False
    pid = marker.read_text().strip()
    if not pid.isdecimal():
        return False
    command = subprocess.run(['ps', '-p', pid, '-o', 'command='], capture_output=True, text=True)
    return str(HERE / 'prepare_window.py') in command.stdout and folder.parents[1].name in command.stdout


@lru_cache(maxsize=12)
def checkpoint_trace(path, revision):
    """Read an atomically published pose checkpoint after the writer exits."""
    rows = read(path)
    if not rows:
        return None
    samples = rows[::max(1, math.ceil(len(rows)/400))]
    if samples[-1] is not rows[-1]:
        samples.append(rows[-1])
    xyz = np.asarray([row['T_local_camera'] for row in samples])[:, :3, 3]
    trace = dict(count=len(rows), xy=xyz[:, :2].tolist(), truth=[])
    try:
        from s3e.score import associate, fit
        inputs = path.parent.parent/'input'
        cfg = read(inputs/'references.json')[rows[0]['robot_id']]
        gt = np.loadtxt(inputs/cfg['path'], ndmin=2)
        stamps = np.array([row['stamp_ns']/1e9 for row in samples])
        mask, truth = associate(stamps, gt, 1.5)
        rot, shift = fit(xyz[mask], truth[mask])
        trace.update(xy=(xyz[mask]@rot+shift)[:, :2].tolist(), truth=truth[mask,:2].tolist())
    except (ValueError, OSError):
        pass
    return trace


def completed_tracks(folder):
    tracks = {}
    for robot in ROVERS.values():
        path = folder/'tmp-checkpoint'/f'{robot}-poses.json'
        try:
            trace = checkpoint_trace(path, path.stat().st_mtime_ns)
        except FileNotFoundError:
            continue
        if trace:
            tracks[robot] = trace
    return tracks


def preparation_progress(folder, meta, full, count):
    counts = {}
    targets = {}
    stage = 'Preparing source'
    for robot, alias in ROVERS.items():
        targets[robot] = min(meta['topics'][f'/{robot}/{side}_camera/compressed'] for side in ('left','right')) if full else count
        index = next(folder.glob(f'tmp*/rectified-cache/{alias}/frames.tsv'), None)
        try:
            counts[robot] = index.read_bytes().count(b'\n') if index else 0
        except FileNotFoundError:
            counts[robot] = 0
    if any(counts.values()):
        stage = 'Reading and rectifying stereo pairs'
    replay = sorted(folder.glob('tmp*/kit-*/replay.log'))
    detail = ''
    if replay:
        log = replay[-1]
        stage = 'Estimating odometry for ' + next(name for name,alias in ROVERS.items() if log.parent.name.endswith(alias))
        try:
            with log.open('rb') as f:
                f.seek(max(0, log.stat().st_size - 32768))
                matches = re.findall(rb'Iteration (\d+/\d+)', f.read())
            if matches:
                detail = matches[-1].decode() + ' frames'
            if log.parent.name.endswith('rover_c') and (folder/'tmp-checkpoint/rover_c-poses.json').exists():
                stage, detail = 'Saving prepared recording', ''
        except FileNotFoundError:
            pass
    return dict(status='running', stage=stage, counts=counts, targets=targets, detail=detail, tracks=completed_tracks(folder))


def window_status(entry,offset,count,launch):
    meta=entry['meta']
    if not args.library or not args.cli or not meta or not any('camera' in t for t in meta['topics']):
        raise ValueError('This recording does not support stereo window preparation')
    full = count is None
    if full:
        if offset:
            raise ValueError('Full recording starts at the beginning of the bag')
        pair_budget = sum(min(meta['topics'][f'/{robot}/{side}_camera/compressed'] for side in ('left','right')) for robot in ROVERS)
    elif not 0<=offset<meta['duration'] or not 2<=count<=300:
        raise ValueError('Choose a valid source offset and 2–300 frames per robot')
    key=FULL_WINDOW if full else f'{offset}-{count}'
    folder=args.library/meta['path'].split('/')[-1]/'windows'/key
    with window_lock:
        if (folder/'cache/manifest.json').exists():return dict(status='ready',window=key)
        job=window_jobs.get(folder)
        if running(folder):return preparation_progress(folder, meta, full, count)
        if not launch:
            if job or (folder/'worker.pid').exists():return dict(status='failed',message=(folder/'prepare.log').read_text()[-700:])
            return dict(status='new')
        if any(running(marker.parent) for marker in args.library.glob('*/windows/*/worker.pid')):raise ValueError('A source window is already preparing')
        # Both robots share the staging volume. Budget for stereo PNGs, depth,
        # previews and one odometry database; sample the retained cache only once.
        free_mib = shutil.disk_usage(args.library).free // 1024**2
        total_pairs = pair_budget if full else count * len(ROVERS)
        required_mib = 64 + math.ceil(1.25 * total_pairs)
        staging = folder/'tmp-checkpoint/rectified-cache'
        if staging.is_dir():
            retained = sum(p.stat().st_size for p in staging.rglob('*') if p.is_file())
            indexed = sum(f.read_bytes().count(b'\n') for f in staging.glob('*/frames.tsv'))
            if indexed >= 500:
                required_mib = 768 + math.ceil(1.1 * retained / 1024**2 * total_pairs / indexed)
            required_mib = max(768, required_mib - retained // 1024**2)
        if free_mib < required_mib:
            raise ValueError(f'Window preparation needs an estimated {required_mib} MiB; '
                             f'{free_mib} MiB available on {args.library}.')
        folder.mkdir(parents=True,exist_ok=True)
        with (folder/'prepare.log').open('a') as log:
            print('Starting preparation; reusing available checkpoints.', file=log, flush=True)
            window_jobs[folder]=subprocess.Popen([sys.executable,str(HERE/'prepare_window.py'),
                '--library',str(args.library),'--cli',str(args.cli),'--path',meta['path'],
                '--offset',str(offset),*(['--full'] if full else ['--frames',str(count)]),'--custom'],stdout=log,stderr=log)
        (folder/'worker.pid').write_text(str(window_jobs[folder].pid))
        return preparation_progress(folder, meta, full, count)


class Handler(BaseHTTPRequestHandler):
    def send(self,data,kind='application/json',status=200):
        if kind=='application/json':data=json.dumps(data,allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type',kind)
        self.send_header('Content-Length',str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def serve(self, method):
        try:
            parsed=urlparse(self.path)
            q={k:v[0] for k,v in parse_qs(parsed.query).items()}
            entry=entries[int(q.get('recording','0'))]
            if method=='GET' and parsed.path in ('/','/ui.js','/ui.css'):
                name={'/':'index.html','/ui.js':'ui.js','/ui.css':'ui.css'}[parsed.path]
                return self.send((HERE/name).read_bytes(),{'/':'text/html','/ui.js':'text/javascript','/ui.css':'text/css'}[parsed.path])
            folder=entry['folder']
            meta=entry['meta']
            library_entry=(args.library/meta['path'].split('/')[-1]) if args.library and meta else None
            window_root=library_entry/'windows' if library_entry else None
            windows=sorted(p.parent.parent.name for p in window_root.glob('*/cache/manifest.json')) if window_root else []
            window=q.get('window','')
            if window:
                if window not in windows:raise ValueError('Unknown prepared window')
                folder=window_root/window
            ready=(folder/'cache/manifest.json').is_file()
            if parsed.path.startswith('/api/workspace'):
                import uuid
                full=window_root/FULL_WINDOW if window_root else None
                prepared=bool(full and (full/'cache/manifest.json').exists())
                path=parsed.path
                if path=='/api/workspace' and method=='GET':
                    settings=validate_config(load_config(HERE.parent/'three_rovers.json')['backend'])
                    return self.send(dict(names=[e['label'] for e in entries],meta=meta,ready=prepared,
                        references=read(entry['preview']) if entry['preview'] and entry['preview'].exists() else {},
                        dashboard=args.dashboard_port,full_window=FULL_WINDOW,capacity={k:settings[k] for k in ('max_keyframes','max_submaps','max_store_bytes')},
                        observations=len(open_recording(full).rows) if prepared else None))
                if path=='/api/workspace/gnss':
                    if not library_entry or not any(t.endswith('/fix') for t in meta['topics']):
                        return self.send({})
                    inputs=(full if prepared else library_entry)/'input'
                    return self.send(reports.reference_map(inputs,open_recording(full).origin/1e9 if prepared else None))
                if path=='/api/workspace/odometry' and prepared:
                    return self.send(reports.odometry(open_recording(full)))
                if path=='/api/workspace/pair' and method=='POST' and prepared:
                    if self.headers.get('Origin') not in (None,'http://'+self.headers.get('Host','')):
                        raise ValueError('Invalid origin')
                    return self.send(jobs.pair(open_recording(full)))
                if path=='/api/workspace/live':
                    state=dashboard_state() if args.dashboard_port else {}
                    batch=next((p for p in sorted(args.output.glob('pair-*/input.txt'),key=lambda f:f.stat().st_mtime,reverse=True)
                                if prepared and p.read_text()==open_recording(full).digest),None)
                    if batch:
                        failures=[]
                        for mode in ('geometry','semantic'):
                            failed=args.output/(batch.parent.name+'-'+mode)/'failure'
                            if failed.exists():failures.append(mode+': '+failed.read_text()[-400:])
                        state['batch_status']=' · '.join(failures) or ('Both methods finished' if (batch.parent/'done').exists() else
                            ('Running '+read(batch.parent/'status.json')['mode'] if jobs.active==batch.parent.name and (batch.parent/'status.json').exists() else 'Queued or interrupted'))
                    return self.send(state)
                runs=reports.history(entry,args.output)
                if path=='/api/workspace/history':
                    return self.send(sorted((reports.archived(f) for f in runs.values()),key=lambda r:r['date'],reverse=True))
                run=runs.get(q.get('id'))
                if run and path=='/api/workspace/report':
                    return self.send(reports.evidence(run))
                if run and path=='/api/workspace/artifact' and q.get('file') in reports.evidence(run)['artifacts']:
                    name=q['file']
                    file_path=(run.parent if name=='odometry.json' else run)/name
                    return self.send(file_path.read_bytes(),'image/png' if name.endswith('.png') else 'application/octet-stream')
                if run and path=='/api/workspace/frame':
                    prov=read(run/'provenance.json')
                    sources=[entry['folder'],library_entry]+([p for p in window_root.iterdir() if p.is_dir()] if window_root and window_root.exists() else [])
                    for source in sources:
                        manifest=source/'cache/manifest.json'
                        if manifest.is_file() and hashlib.sha256(manifest.read_bytes()).hexdigest()==prov['manifest_sha256']:
                            rec=open_recording(source)
                            for idx,row in enumerate(rec.by_robot[q['robot']]):
                                if str(row['stamp_ns'])==q['stamp']:
                                    kind,data=rec.image(q['robot'],idx,'rectified')
                                    return self.send(data,kind)
                    raise ValueError('Original frame archive unavailable')
                raise ValueError('Requested full recording or result unavailable')
            if parsed.path=='/api/prepare':
                if method=='POST' and self.headers.get('Origin') not in (None,'http://'+self.headers.get('Host','')):
                    return self.send({'error':'Invalid origin'},status=403)
                if method=='POST' and q.get('scope')!='full':raise ValueError('Select a full recording')
                return self.send(window_status(entry,int(q.get('offset',0)),None if q.get('scope')=='full' else int(q['count']),method=='POST'))
            if parsed.path=='/api/data' and method=='GET':
                preview=entry['preview']
                active=next((m.parent.name for m in window_root.glob('*/worker.pid') if m.parent.name not in windows and running(m.parent)), None) if window_root else None
                recoverable=sorted((m for m in window_root.glob('*/tmp-checkpoint') if m.parent.name not in windows and m.parent.name!=active), key=lambda m:m.stat().st_mtime,reverse=True) if window_root else []
                metadata=dict(retry_window=recoverable[0].parent.name if recoverable else None,dashboard_port=args.dashboard_port,active_window=active,windows=windows,can_prepare=bool(args.cli and library_entry and any('camera' in t for t in meta['topics'])),names=[e['label'] for e in entries],catalog=entry['meta'],ready=ready,
                              references=read(preview) if preview and preview.exists() else {})
                if not ready:
                    return self.send(dict(**metadata,end=0,frames={}))
                rec=open_recording(folder)
                return self.send(dict(**metadata,end=rec.end,frames=rec.frames,previews=rec.previews))
            if parsed.path=='/api/trajectory' and method=='POST':
                import io
                from s3e.score import associate,fit,error_stats
                if self.headers.get('Origin') not in (None,'http://'+self.headers.get('Host','')):
                    return self.send({'error':'Invalid origin'},status=403)
                robot=q['robot']
                if robot not in ('alpha','bob','carol') or not entry['meta']:
                    raise ValueError('Unknown reference track')
                n=int(self.headers.get('Content-Length',0))
                if not 0<n<=16*1024**2:raise ValueError('Choose a trajectory file up to 16 MB')
                estimate=np.loadtxt(io.BytesIO(self.rfile.read(n)),ndmin=2)
                if estimate.shape[1] not in (4,8) or not np.isfinite(estimate).all() or np.any(np.diff(estimate[:,0])<=0):
                    raise ValueError('Expected increasing timestamps and finite metric XYZ positions')
                gt=reference_track(entry['meta']['path'],robot,folder)
                ok,truth=associate(estimate[:,0],gt,1.5)
                pos=estimate[ok,1:4];rot,shift=fit(pos,truth[ok])
                return self.send(dict(total=len(estimate),**error_stats(pos@rot+shift,truth[ok])))
            if not ready:
                raise ValueError('This recording has no prepared stereo observations')
            rec=open_recording(folder)
            if method=='GET' and parsed.path=='/api/image':
                kind,data=rec.image(q['robot'],int(q['frame']),q['kind'])
                return self.send(data,kind)
            if parsed.path=='/api/run':
                if method=='POST':raise ValueError('Launch a full-bag comparison from Collaborative SLAM')
                if method=='POST' and self.headers.get('Origin') not in (None,'http://'+self.headers.get('Host','')):
                    return self.send({'error':'Invalid origin'},status=403)
                return self.send(jobs.request(rec,int(q['start']),int(q['end']),q['mode'],method=='POST',q.get('replay','')))
            self.send({'error':'Unknown resource'},status=404)
        except (BrokenPipeError,ConnectionResetError):
            pass
        except (ValueError,KeyError,IndexError,OSError) as exc:
            self.send({'error':str(exc)},status=400)

    def do_GET(self): self.serve('GET')
    def do_POST(self): self.serve('POST')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('recordings',type=Path,nargs='*')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--semantic-python',default=sys.executable)
    p.add_argument('--cli',type=Path,help='RTAB-Map stereo dataset executable for additional windows')
    p.add_argument('--library',type=Path,help='Directory of prepared S3E catalog windows')
    p.add_argument('--dashboard-port',type=int,default=0)
    p.add_argument('--port',type=int,default=8765)
    args=p.parse_args()
    if not args.recordings and not args.library:
        p.error('provide --library or a prepared recording')
    if args.library:
        args.library.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    catalog=read(HERE/'catalog.json')
    entries=[]
    seen=set()
    for path in args.recordings:
        name=next(iter(read(path/'cache/manifest.json')['observations']))['session_id']
        meta=next((m for m in catalog if m['path'].split('/')[-1]==name),None)
        seen.add(name)
        preview=args.library/name/'reference-preview.json' if args.library else None
        entries.append(dict(folder=path.resolve(),meta=meta,preview=preview,label=meta['name'] if meta else path.name))
    if args.library:
        for meta in catalog:
            name=meta['path'].split('/')[-1]
            if name in seen:continue
            folder=args.library.resolve()/name
            entries.append(dict(folder=folder,meta=meta,preview=folder/'reference-preview.json',label=meta['name']))
    jobs=Jobs()
    if args.dashboard_port:
        from collab_dashboard import CollaborativeDashboard
        dashboard_file = args.output.resolve() / 'dashboard-live.json'
        def dashboard_preparation():
            if not args.library:
                return None
            markers=args.library.glob(f'*/windows/{FULL_WINDOW}/worker.pid')
            marker=max(markers,key=lambda p:p.stat().st_mtime,default=None)
            if marker and (not dashboard_file.exists() or marker.stat().st_mtime>=dashboard_file.stat().st_mtime):
                return marker.parent
            return None

        def preparation_cache(folder):
            final=folder/'cache'
            return final if final.is_dir() else folder/'tmp-checkpoint/rectified-cache'

        def dashboard_state():
            folder=dashboard_preparation()
            if folder:
                cache=preparation_cache(folder)
                meta=next(m for m in catalog if m['path'].split('/')[-1]==folder.parents[1].name)
                status=('Ready for evaluation' if (folder/'cache/manifest.json').exists() else
                        'Preparing stereo inputs' if running(folder) else 'Preparation interrupted')
                robots=[]
                for name,alias in ROVERS.items():
                    index=cache/alias/'frames.tsv'
                    try:
                        count=index.read_bytes().count(b'\n')
                    except FileNotFoundError:
                        count=0
                    target=min(meta['topics'][f'/{name}/{side}_camera/compressed'] for side in ('left','right'))
                    robots.append(dict(robot_id=alias,name=name,session_id=meta['name'],prepared=count,target=target))
                return dict(mode='recorded_replay',preparing=True,replay_label=meta['name']+' · '+status,robots=robots)
            if dashboard_file.exists():
                return read(dashboard_file)['snapshot']
            return dict(mode='recorded_replay', replay_label='Waiting for a CrossMaps evaluation')
        def dashboard_image(robot, view):
            folder=dashboard_preparation()
            if folder:
                if view!='rgb' or robot not in ROVERS.values():
                    return None
                base=preparation_cache(folder)/robot
                try:
                    with (base/'frames.tsv').open('rb') as index:
                        index.seek(max(0,(base/'frames.tsv').stat().st_size-1024))
                        lines=index.read().split(b'\n')
                    stamp=lines[-2].split()[0].decode()
                    return (base/(stamp+'-raw-left.jpg')).read_bytes(),'image/jpeg'
                except (OSError,IndexError):
                    return None
            if view != 'rgb' or not dashboard_file.exists():
                return None
            image = read(dashboard_file)['images'].get(robot)
            if image and Path(image).is_file():
                return Path(image).read_bytes(), 'image/jpeg' if Path(image).suffix.lower() in ('.jpg','.jpeg') else 'image/png'
        dashboard = CollaborativeDashboard(dashboard_state, None, dashboard_image, port=args.dashboard_port).start()
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    print(f'S3E review at http://127.0.0.1:{server.server_port}',flush=True)
    server.serve_forever()
