"""E37 post-hoc Room 0 robustness. Do not select or deploy a best seed."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import signature37 as model
from signature_run37 import sources, indoor_predict28, indoor_arms28, native_memo, Evidence, base, pipe

SEEDS = range(370001,370011)


def choose(frames, seed):
    fixed = model.planes

    @lru_cache(None)
    def projections(d):
        random = np.random.default_rng(seed)
        return random.normal(size=(d,model.BITS)).astype("f"),fixed(d)[1]
    with patch.object(model,"planes",projections):
        return model.plan(frames)[0]["reuse"]


def run(root, folder):
    out = folder/"seed-sweep"
    out.mkdir()
    cv2.setNumThreads(1)
    frames,_,receipt = indoor_predict28.stream(root/"room0")
    code = sources()
    plans = {i:choose(frames,i) for i in SEEDS}
    memo = native_memo(root/"room0",receipt)
    needed = {(q,t) for orders,_ in plans.values() for (q,_),ts in orders.items() for t in ts}
    missing = sorted(needed-memo.keys())
    print(len(missing),"new directed fits")
    inventory = indoor_arms28._Packets()
    with ThreadPoolExecutor(2) as pool:
        ev = Evidence(frames,memo,pool)
        inventory.packets.update(ev.packets)
        memo.update(zip(missing,pool.map(lambda pair:ev.native(*pair),missing)))
    hashes = {}
    for seed,plan in plans.items():
        path = out/f"{seed}.json"
        base.dump(path,base.replay(frames,pipe.ARMS["A"],plan,inventory,memo))
        hashes[str(seed)] = base.digest(path)
    if sources()!=code or hashes[str(min(SEEDS))] != base.digest(folder/"room0"/"reuse.json"):
        raise ValueError("Primary run not reproduced")
    base.dump(out/"seal.json",dict(code=code,driver=base.digest(Path(__file__)),
                                  inputs=receipt,hashes=hashes))


def score(root, folder):
    from signature_score37 import reference, outcome, error, summary, audit
    out = folder/"seed-sweep"
    seal = json.loads((out/"seal.json").read_bytes())
    frames,_,receipt = indoor_predict28.stream(root/"room0",images=False)
    if seal["code"]!=sources() or seal["inputs"]!=receipt or seal["driver"]!=base.digest(Path(__file__)):
        raise ValueError("Invalid trial")
    ref = reference("room0")
    data = {f["id"]:f for f in frames}
    gt = {k:ref[f["robot_id"]][f["index"]] for k,f in data.items()}

    def judge(q,t,T):
        return outcome(error(T,np.linalg.inv(gt[t])@gt[q]),.10)
    results = {}
    expected = [(q,b) for q,b,_ in json.loads((folder/"room0"/"reuse.json").read_bytes())["queries"]]
    for seed in SEEDS:
        path = out/f"{seed}.json"
        if base.digest(path)!=seal["hashes"][str(seed)]:
            raise ValueError("Changed outputs")
        pred = json.loads(path.read_bytes())
        audit(pred,expected,data)
        row,_ = summary(pred,data,judge,None)
        results[str(seed)] = dict(hits=row["hits"],links=row["good_links"],bytes=row["bytes"],
                                  ab=row["first_correct_s"].get("rover_a:rover_b"),
                                  wrong_proofs=row["proofs"]["wrong"])
    print(results)
    return dict(results=results,seal=base.digest(out/"seal.json"))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("folder",type=Path)
    cli.add_argument("--save",type=Path)
    cli.add_argument("--check",type=Path)
    args = cli.parse_args()
    if args.save:
        base.dump(args.save,score(args.root,args.folder))
    elif args.check:
        if score(args.root,args.folder)!=json.loads(args.check.read_bytes()):
            raise ValueError("Re-score differs")
    else:
        run(args.root,args.folder)
