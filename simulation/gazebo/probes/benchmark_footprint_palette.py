"""Paired CPU microbenchmark of the signed-ID palette used to render optional
instance witnesses. Native archives contain stride-4 labels, expanded by
nearest neighbor to exercise the real 960x540 allocation. No claims about
end-to-end camera latency; refuse one diverging ID or output pixel.
"""
import argparse,json,sys,time
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'crossmaps_dino_experimental'))
from collab_shared_projection import _footprint_palette

def previous(original):
    v,inv=np.unique(original,return_inverse=True)
    vs=list(map(int,v))
    names=[str(e) for e in sorted({x if x>0 else -x-1 for x in vs if x>0 or x< -1})]
    slots={name:i+1 for i,name in enumerate(names)}
    lut=np.array([slots[str(x)] if x>0 else -slots[str(-x-1)]-1 if x< -1 else x for x in vs],np.int32)
    return names,lut[inv].reshape(original.shape)

def run(stocks):
    samples={k:[] for k in ('sort','histogram')};count=0;named=0
    for stock in stocks:
        for path in sorted((stock/'control/rasters').glob('*/*.npz')):
            with np.load(path,allow_pickle=False) as d:
                if len(d['local_ids']):named+=1;continue # already named: reducer not invoked
                raw=d['owners'].repeat(4,0).repeat(4,1)
            if raw.shape!=(540,960):raise ValueError('These fixtures use 960x540 sensors and stride 4')
            methods=list(zip(samples,(previous,_footprint_palette)))
            for rep in range(3):
                result=[]
                for name,fn in (methods if (rep+count)%2 else reversed(methods)):
                    t=time.perf_counter();names,ids=fn(raw);samples[name].append((time.perf_counter()-t)*1e3)
                    result.append((names,ids))
                if result[0][0]!=result[1][0] or not np.array_equal(result[0][1],result[1][1]):
                    raise ValueError('Palette changed')
            count+=1
    return dict(raw_frames=count,already_named_frames=named,shape=[540,960],repetitions=3,
                cpu_elapsed_ms={k:dict(mean=float(np.mean(v)),p50=float(np.median(v)),p95=float(np.percentile(v,95)))
                                for k,v in samples.items()},scope=__doc__)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stocks',type=Path,nargs='+')
    p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    with a.out.open('x') as out:json.dump(run(a.stocks),out,indent=2,allow_nan=False)
