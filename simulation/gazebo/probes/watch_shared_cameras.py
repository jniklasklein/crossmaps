"""Read-only live display check for a single named simulator run.

Sample the served JPEGs, not just the identity graph. Only count shared IDs
when each image agrees with that rover's graph revision before and after the
sample. A pair of previews is not two synchronized sensor measurements.
"""
import argparse
import json
from pathlib import Path
import time
from urllib.error import URLError
from urllib.request import urlopen


def read(route_dir, timeout=6):
    url = 'http://127.0.0.1:8767/api/'
    def state():
        with urlopen(url+'state', timeout=timeout) as reply:
            snap = json.load(reply)
        if (snap.get('central_domain') != 82 or
                Path(snap.get('run_dir','')).name != 'benchmark-'+route_dir.name):
            raise ValueError('Not the requested simulation run')
        return {r['robot_id']:(r.get('session_id'),r.get('shared_entity_revision')) for r in snap['robots']}
    before = state()
    if set(before) != {'rover_a','rover_b'}:return
    ids, ages, photos = [], [], []
    for robot,(_,rev) in sorted(before.items()):
        with urlopen(url+'image?robot='+robot+'&view=shared_entity',timeout=timeout) as reply:
            headers=reply.headers
            if not rev or rev != headers.get('X-CrossMaps-Identity-Revision'):return
            if headers.get('X-CrossMaps-Visible-Shared-Ids-Truncated')!='0':return
            ids.append(set(json.loads(headers['X-CrossMaps-Visible-Shared-Ids'])))
            ages.append(float(headers['X-CrossMaps-Image-Age-S']))
            photos.append(reply.read(3_000_001))
    if state()!=before or max(map(len,photos))>3_000_000:return
    return sorted(set.intersection(*ids)), ages, photos


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sim',type=Path)
    parser.add_argument('--seconds',type=int,default=420,choices=range(1,901),metavar='1..900')
    parser.add_argument('--output',type=Path,help='Optional existing empty directory for at most two original JPEGs.')
    args=parser.parse_args()
    if args.output and (not args.output.is_dir() or any(args.output.iterdir()) or '.runtime' in args.output.resolve().parts):
        parser.error('Output must be empty and outside recordings')
    deadline=time.monotonic()+args.seconds
    last=None; best=None
    while time.monotonic()<deadline:
        route=json.loads((args.sim/'route.json').read_text())
        if route.get('run_id')!=args.sim.name:raise SystemExit('Route/run ID mismatch')
        try: result=read(args.sim)
        except (URLError,TimeoutError):result=None
        if result is not None:
            ids,ages,photos=result
            key=route['phase_id'],tuple(ids)
            if key!=last:
                print(json.dumps(dict(phase=key[0],common=ids,overlay_age_s=ages)),flush=True);last=key
            if ids and (best is None or (len(ids),-max(ages))>best[0]):
                best=((len(ids),-max(ages)),key,photos)
        if route['status'] in ('completed','cancelled','failed'):break
        time.sleep(6)
    if best and args.output:
        for robot,photo in zip(('rover_a','rover_b'),best[2]):
            with (args.output/(robot+'.jpg')).open('xb') as target:target.write(photo)
    print(json.dumps(dict(best=None if best is None else best[1])),flush=True)
