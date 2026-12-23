"""Independent byte audit and fixed-schedule sensitivity to geometry eviction.

Do not change nominations after an eviction: refetch the selected geometry.
This is a storage what-if, not an online rerank or a bound on process RSS.
"""
import argparse
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path
import json

import collab_scene_pipeline as pipe
from indoor_arms28 import read_predictions
from indoor_predict28 import SCENES, stream
from scene_replay27 import digest, dump
from signature_run37 import sources


def bill(queries, owners, lengths, capacity):
    # One receiver shares its geometry budget among all remote publishers.
    caches = defaultdict(OrderedDict)
    load = Counter()
    count = Counter()
    peak = 0
    for q,_,targets in queries:
        receiver = owners[q]
        cache = caches[receiver]
        for t in targets:
            if t not in cache:
                count["geometry"] += lengths[t] + pipe._nbytes("geometry",t)
                count["requests"] += pipe._nbytes("get",t,["geometry"])
                count["downloads"] += 1
                if capacity and len(cache) >= capacity:
                    _,size = cache.popitem(last=False)
                    load[receiver] -= size
                cache[t] = lengths[t]
                load[receiver] += lengths[t]
                peak = max(peak,load[receiver])
            cache.move_to_end(t)
    return dict(count, peak=peak)


def study(root, out, name):
    frames,_,receipt = stream(root/name)
    seal = json.loads((out/name/"seal.json").read_bytes())
    original,older = read_predictions(root/name/"predictions")
    if seal["code"] != sources() or original["inputs"] != receipt or seal["inputs"] != receipt:
        raise ValueError("Incompatible inputs")
    sizes = {f["id"]:len(pipe.pack(f)[0]) for f in frames}
    owners = {f["id"]:f["robot_id"] for f in frames}
    arms = {"image":older["A"],"graph":older["C"]}
    for key in ("image_cache","spatial","reuse"):
        p = out/name/(key+".json")
        if digest(p) != seal["hashes"][key]:
            raise ValueError("Changed requests")
        arms[key] = json.loads(p.read_bytes())
    results = {}
    for key,pred in arms.items():
        results[key] = {}
        for limit in (None,64,32,16):
            row = bill(pred["queries"], owners, sizes, limit)
            row["bytes"] = row["requests"]+row["geometry"]+pred["wire"]["directory"]
            if limit is None and row["bytes"] != pred["bytes"]:
                raise ValueError("Geometry accounting mismatch")
            results[key][str(limit or "unlimited")] = row
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("folder",type=Path)
    cli.add_argument("--scenes",nargs="+",default=SCENES)
    cli.add_argument("--save",type=Path)
    cli.add_argument("--check",type=Path)
    args = cli.parse_args()
    rows = {n:study(args.root,args.folder,n) for n in args.scenes}
    totals = {}
    for key,limits in next(iter(rows.values())).items():
        totals[key] = {}
        for limit in limits:
            values = [r[key][limit] for r in rows.values()]
            totals[key][limit] = dict(bytes=sum(v["bytes"] for v in values),
                                      downloads=sum(v["downloads"] for v in values),
                                      peak=max(v["peak"] for v in values))
        print(key,totals[key])
    report = dict(scenes=rows,totals=totals,code=digest(Path(__file__)))
    if args.save:
        dump(args.save,report)
    if args.check and json.loads(args.check.read_bytes()) != report:
        raise ValueError("Cache audit differs")
