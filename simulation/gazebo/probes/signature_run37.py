"""E37 predictions. Reuse E28 pair math only; charge each subscriber independently."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import cv2
import numpy as np
import indoor_predict28
import indoor_arms28
import scene_replay27 as base
import scene_maze27
import signature37
from memory_replay29 import native_memo, Evidence
import collab_scene_pipeline as pipe
import collab_visual_matches as features


def sources():
    import memory_replay29
    return {**indoor_predict28.fingerprint(),**{p.name:base.digest(p) for p in
            [Path(__file__),Path(signature37.__file__),Path(memory_replay29.__file__),Path(scene_maze27.__file__)]}}


def run(root, out, scene, workers):
    code=sources()
    folder=out/scene
    folder.mkdir(exist_ok=False)
    cv2.setNumThreads(1)
    if scene in scene_maze27.CLIPS:
        frames,_,receipt=scene_maze27.load(scene,out)
        memo={}
    else:
        frames,_,receipt=indoor_predict28.stream(root/scene)
        memo=native_memo(root/scene,receipt)
    start=time.monotonic()
    plans,costs,times,ranks=signature37.plan(frames)
    base.dump(folder/"ranks.json",ranks)
    print(scene,"ranked",times,flush=True)
    pairs={(q,t) for orders,_ in plans.values() for (q,_),ts in orders.items() for t in ts}
    missing=sorted(pairs-memo.keys(),key=lambda x:(x[1],x[0]))
    print(scene,len(missing),"new of",len(pairs),flush=True)
    with ThreadPoolExecutor(workers) as pool:
        inventory=indoor_arms28._Packets()
        ev=Evidence(frames,memo,pool)
        inventory.packets.update(ev.packets)
        features._CACHE_LIMIT=4*len(frames)
        for i,T in enumerate(pool.map(lambda p:ev.native(*p), missing)):
            memo[missing[i]]=T
            if (i+1)%500==0:print(scene,i+1,len(missing),round(time.monotonic()-start,1),flush=True)
        features._CACHE.clear()
    pred={}
    for arm,plan in plans.items():
        result=base.replay(frames,pipe.ARMS["A"],plan,inventory,memo)
        if arm=="refine":
            for k,v in costs.items():
                result["wire"][k]=result["wire"].get(k,0)+v
                result["bytes"]+=v
        assert sum(result["wire"].values())==result["bytes"]
        base.dump(folder/(arm+".json"),result)
        pred[arm]=base.digest(folder/(arm+".json"))
        print(scene,arm,result["bytes"],len(result["proofs"]),flush=True)
    assert code==sources()
    base.dump(folder/"seal.json",dict(code=code,inputs=receipt,hashes=pred,
        ranks=base.digest(folder/"ranks.json"),new=len(missing),pairs=len(pairs),seconds=times))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("scenes",nargs="+")
    cli.add_argument("--workers",type=int,default=7)
    args=cli.parse_args()
    for scene in args.scenes:
        run(args.root,args.out,scene,args.workers)
