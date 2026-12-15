"""E14: two-agent street refinement. Fixed anchors, no reference in the optimizer."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct
import zlib

import numpy as np
from dense_fit import points, refine, sample, transform
import mv_roman_graph as graph
from mv_roman_replay import e9
from s3e_replay import ev

ROOT = Path(__file__).resolve().parents[1]/'baselines/object-guided-submaps-20261215'


def surfaces(frames,keys,radius=4.5):
    """Assemble local neighbourhoods without a cross-agent motion prior."""
    lookup = {f['id']:f for f in frames}
    by_id = {}
    out = {}
    for key in sorted(keys):
        anchor = lookup[key]['T_local_camera']
        group = []
        for f in frames:
            pose = f['T_local_camera']
            if np.linalg.norm(pose[:3,3]-anchor[:3,3])>radius:
                continue
            if f['id'] not in by_id:
                by_id[f['id']] = points(f,stride=5)
            group.append(transform(by_id[f['id']],np.linalg.inv(anchor)@pose))
        out[key] = sample(np.vstack(group),.035,70000)
    return out


def encode(clouds):
    buf = bytearray()
    for key,xyz in sorted(clouds.items()):
        tag = key.encode()
        if not np.all(np.isfinite(xyz)) or np.any(np.abs(xyz)>32):
            raise ValueError('Surface outside packet range')
        buf.extend(struct.pack('<II',len(tag),len(xyz)))
        buf.extend(tag)
        buf.extend(np.rint(xyz*1000).astype('<i2').tobytes())
    return zlib.compress(buf,1)


def decode(payload):
    data = zlib.decompress(payload)
    out = {}
    p = 0
    while p<len(data):
        n,m = struct.unpack_from('<II',data,p)
        p += 8
        k = data[p:p+n].decode()
        p += n
        if k in out:
            raise ValueError('Duplicate anchor')
        out[k] = np.frombuffer(data,'<i2',3*m,p).reshape(-1,3)/1000.
        p += 6*m
    return out


def run_blind(frames,expected,cap):
    owners = [[f for f in frames if f['robot_id']==r] for r in sorted(set(f['robot_id'] for f in frames))]
    packets = [graph.packet(graph.summarize(stream)) for stream in owners]
    seed = graph.evaluate(packets,cap)
    if not seed.get('primary',{}).get('accepted'):
        return dict(skipped='no_seed',bytes=seed.get('bytes',0),cap=cap)
    rows = seed['estimates']
    # Audit binding only: E13 decisions are not used to select the windows.
    if [r['ids'] for r in rows]!=expected:
        raise ValueError('Not the E13 contacts')
    a,b = [surfaces(stream,{r['ids'][i] for r in rows}) for i,stream in enumerate(owners)]
    extra = encode(a)
    reply = 256*len(rows)
    total = sum(map(len,packets))+len(extra)+4+reply
    if total>cap:
        return dict(skipped='cap',bytes=sum(map(len,packets)),cap=cap,required=total)
    remote = decode(extra)
    for r in rows:
        i,j = r['ids']
        fit = refine(remote[i],b[j],r['local'])
        r['fit'] = fit
        r['dense'] = fit['T'] if fit['ok'] else r['local']
        print(i,j,fit['reason'],np.round([fit.get(k,0) for k in ('before','after','shift','angle')],4),flush=True)
    return dict(cap=cap,bytes=total,objects=seed['bytes'],surface=len(extra)+4,reply=reply,rows=rows)

def report(rows,ref,arm):
    values = []
    for r in rows:
        a,b = r['ids']
        if ref[a] is not None and ref[b] is not None:
            values.append(ev.error(r[arm],np.linalg.inv(ref[b])@ref[a]))
    if not values:
        return dict(n=0)
    d = np.array(values)
    return dict(n=len(d),errors=d,rmse=np.sqrt(np.mean(d**2,axis=0)),
                passed=int(((d[:,0]<=.1)&(d[:,1]<=5)).sum()))


def run(folder,out):
    if out.exists():
        raise FileExistsError(out)
    frozen = json.loads((ROOT/'roman-dense.json').read_bytes())
    frames = e9.load(folder,features=False)
    cap = frozen['budgets']['cold']['bytes']
    if ev.sha(folder/'adapter.json')!=frozen['adapter']:
        raise ValueError('Different captures')
    result = run_blind(frames,[r['ids'] for r in frozen['result']['estimates']],cap)
    sealed = json.dumps(ev.plain(result),sort_keys=True,allow_nan=False).encode()
    result['sha256'] = sha256(sealed).hexdigest()
    result['scores'] = {}
    for key in ('reference','reference_lidar'):
        labels = json.loads((folder/(key+'.json')).read_bytes())
        for arm in ('local','dense'):
            score = report(result.get('rows',[]),labels,arm)
            result['scores'][key+'_'+arm] = score
            print(key,arm,score.get('rmse'),score.get('passed'))
    with out.open('x') as stream:
        json.dump(ev.plain(result),stream,indent=2,allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('out',type=Path)
    run(**vars(parser.parse_args()))
