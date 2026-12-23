"""E37 secondary diagnostics, after prediction: rank depth versus pooled positives.

We only know which transforms pass for pairs that at least one arm selected.
Never interpret these as recall@k for exhaustive, independently labelled overlap.
"""
import argparse
from collections import defaultdict
from itertools import groupby
import json
from pathlib import Path
import time

import numpy as np
import collab_scene_pipeline as pipe
from collab_evaluation import error
from indoor_arms28 import read_predictions
from indoor_evaluate28 import reference
from indoor_predict28 import SCENES, stream
from scene_replay27 import digest, dump
from scene_score27 import outcome
from signature_run37 import sources
from signature37 import ARMS

BASE = {"image": ("A","global"), "objects": ("B","objects"), "graph": ("C","graph")}
KS = (1, 2, 5, 10)


def baseline(frames, mode):
    index = pipe.Directory(mode)
    rows = []
    seconds = 0.
    for _, batch in groupby(frames, key=lambda x:x["arrival_s"]):
        now = list(batch)
        for f in now:
            index.ingest(f["robot_id"], f["source_id"], pipe.encode(f,mode))
        for f in now:
            owner,q = f["robot_id"], f["id"]
            for peer in sorted(index.indices):
                if owner != peer:
                    start = time.perf_counter()
                    order = index.indices[owner].rank(q,index.indices[peer],mode)
                    seconds += time.perf_counter()-start
                    rows.append([q,peer,[t for t,_ in order[:10]]])
    return rows, seconds


def prepare(root, folder):
    for name in SCENES:
        frames,_,receipt = stream(root/name)
        seal,old = read_predictions(root/name/"predictions")
        if receipt != seal["inputs"]:
            raise ValueError("Mismatch in releases")
        ranks,seconds = {},{}
        for arm,(control,mode) in BASE.items():
            ranks[arm],seconds[arm] = baseline(frames,mode)
            if [[q,b,ts[:2]] for q,b,ts in ranks[arm]] != old[control]["queries"]:
                raise ValueError(f"Different {arm} ranking")
        dump(folder/(name+"-control-ranks.json"),dict(ranks=ranks,seconds=seconds,code=sources()))
        print(name,seconds,flush=True)


def pool(root,folder,name):
    path = folder/name
    seal = json.loads((path/"seal.json").read_bytes())
    original = json.loads((folder/(name+"-control-ranks.json")).read_bytes())
    if (original["code"] != sources() or seal["code"] != sources()
            or seal["ranks"] != digest(path/"ranks.json")):
        raise ValueError("Different ranking run")
    ranks = original["ranks"]
    ranks.update(json.loads((path/"ranks.json").read_bytes()))
    frames,_,receipt = stream(root/name,images=False)
    base,old = read_predictions(root/name/"predictions")
    if receipt != seal["inputs"] or receipt != base["inputs"]:
        raise ValueError("Mismatched inputs")
    ref = reference(name)
    owner = {f["id"]:f["robot_id"] for f in frames}
    gt = {f["id"]:ref[f["robot_id"]][f["index"]] for f in frames}
    positives = defaultdict(set)
    keys = [(q,b) for q,b,_ in ranks["image"]]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate query")
    for arm in (*BASE,*ARMS):
        if arm in BASE:
            pred = old[BASE[arm][0]]
        else:
            p = path/(arm+".json")
            if digest(p) != seal["hashes"][arm]:
                raise ValueError("Changed outputs")
            pred = json.loads(p.read_bytes())
        if [(q,b) for q,b,_ in pred["queries"]] != keys or [(q,b) for q,b,_ in ranks[arm]] != keys:
            raise ValueError("Unpaired query sequences")
        for q,t,T in pred["rows"]:
            if outcome(error(T,np.linalg.inv(gt[t])@gt[q]),.10) == "correct":
                positives[q,owner[t]].add(t)
    for k,same in (("image_cache","image"),("reuse","spatial")):
        if ranks[k] != ranks[same]:
            raise ValueError("Cache policy changed semantic ranks")
    return dict(queries=len(keys),eligible=len(positives),pairs=sum(map(len,positives.values())),
                coverage={arm:[sum(bool(set(ts[:k]).intersection(positives.get((q,b),())))
                                    for q,b,ts in rows) for k in KS]
                          for arm,rows in ranks.items() if arm not in ("image_cache","reuse")},
                seconds={**original["seconds"],**seal["seconds"]})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("folder",type=Path)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare",action="store_true")
    action.add_argument("--save",type=Path)
    action.add_argument("--check",type=Path)
    args = cli.parse_args()
    if args.prepare:
        prepare(args.root,args.folder)
    else:
        scenes = {n:pool(args.root,args.folder,n) for n in SCENES}
        totals = {k:sum(r[k] for r in scenes.values()) for k in ("queries","eligible","pairs")}
        totals["coverage"] = {k:np.sum([r["coverage"][k] for r in scenes.values()],axis=0).tolist()
                              for k in next(iter(scenes.values()))["coverage"]}
        print(totals)
        report = dict(scenes=scenes,totals=totals,ks=list(KS),code=digest(Path(__file__)))
        if args.save:
            dump(args.save,report)
        elif report != json.loads(args.check.read_bytes()):
            raise ValueError("Rank diagnostics differ")
