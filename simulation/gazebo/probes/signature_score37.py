"""E37. Only score sealed outputs. Zero access to ground truth during nomination."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np

from collab_evaluation import error
import indoor_arms28
from indoor_evaluate28 import reference
from indoor_predict28 import SCENES, stream
from indoor_score28 import _metrics, _propagate, _links
import scene_maze27 as twins
from scene_replay27 import digest, dump
from scene_score27 import summary, read_predictions, outcome
from signature_run37 import sources
from signature37 import ARMS


def audit(pred, expected, data):
    """All variants must have identical release opportunities, not identical picks."""
    keys = [(q,b) for q,b,_ in pred["queries"]]
    if keys != expected or len(keys) != len(set(keys)):
        raise ValueError("Unpaired query schedule")
    paid = set()
    checked = set()
    misses = [0,0]
    for q,b,targets in pred["queries"]:
        a = data[q]["robot_id"]
        if a == b or len(targets)>2 or len(set(targets))!=len(targets):
            raise ValueError("Invalid pair or budget")
        for i,t in enumerate(targets):
            if data[t]["arrival_s"]>data[q]["arrival_s"] or data[t]["robot_id"]!=b:
                raise ValueError("Invalid nomination")
            checked.add((q,t))
            if (a,t) not in paid:
                paid.add((a,t))
                misses[i] += 1
    kept = {(q,t) for q,t,_ in pred["rows"]}
    if not kept <= checked or len(kept)!=len(pred["rows"]):
        raise ValueError("Unpaid or duplicated geometry")
    if sum(pred["wire"].values()) != pred["bytes"]:
        raise ValueError("Incomplete byte accounting")
    return misses


def trace_ab(pred, data, truth, labels):
    """Room 0 case study. Read the actual first supporting proof, not the best."""
    for event in pred["proofs"]:
        rows = [pred["rows"][event[k]] for k in ("earlier", "now")]
        q,t,_ = rows[-1]
        if {data[q]["robot_id"],data[t]["robot_id"]} != {"rover_a","rover_b"}:
            continue
        if not all(labels[a,b] == "correct" for a,b,_ in rows):
            continue
        slots = {(a,b):i for a,_,targets in pred["queries"] for i,b in enumerate(targets,1)}
        proof = []
        for a,b,T in rows:
            dt,dr = error(T,np.linalg.inv(truth[b])@truth[a])
            proof.append(dict(query=a,target=b,slot=slots[a,b],cm=100*float(dt),deg=float(dr)))
        return proof
    return []


def grade(folder, original, negatives):
    n=folder.name
    seal=json.loads((folder/"seal.json").read_bytes())
    if (seal["code"]!=sources() or set(seal["hashes"])!=set(ARMS)
            or digest(folder/"ranks.json")!=seal["ranks"]):
        raise ValueError("Incomplete or changed run")
    preds={}
    for k,h in seal["hashes"].items():
        path=folder/(k+".json")
        if digest(path)!=h:
            raise ValueError("Changed prediction")
        preds[k]=json.loads(path.read_bytes())
    if n in twins.CLIPS:
        base,controls=read_predictions(negatives/n)
        frames,_,receipt=twins.load(n,folder)
    else:
        base,controls=indoor_arms28.read_predictions(original/n/"predictions")
        frames,local,receipt=stream(original/n,images=False)
    if base["inputs"]!=receipt or receipt!=seal["inputs"]:
        raise ValueError("Mismatched inputs")
    preds.update(image=controls["A"],objects=controls["B"],graph=controls["C"])
    data={f["id"]:f for f in frames}
    if n in twins.CLIPS:
        bounds=twins.negative_bounds(n,frames,receipt)
        truth=None
        def judge(q,t,T):
            return twins.classify(bounds,q,t,T)
    else:
        ref=reference(n)
        truth={k:ref[f["robot_id"]][f["index"]] for k,f in data.items()}
        def judge(q,t,T):
            return outcome(error(T,np.linalg.inv(truth[t])@truth[q]),.10)
    report,hits={},{}
    expected = [(q,b) for q,b,_ in controls["A"]["queries"]]
    for arm,p in preds.items():
        misses = audit(p, expected, data)
        labels={(q,t):judge(q,t,T) for q,t,T in p["rows"]}
        row,hits[arm]=summary(p,data,judge,truth)
        first=sum(bool(ts and labels.get((q,ts[0]))=="correct") for q,_,ts in p["queries"])
        row.update(queries=len(p["queries"]),first_hits=first,downloads=sum(misses),
                   first_downloads=misses[0], second_downloads=misses[1])
        if truth is not None:
            row.update(_links(p,data,labels,list(ref)))
            if n == "room0":
                row["ab_evidence"] = trace_ab(p,data,truth,labels)
            dense={a:_propagate(local[a],{f["index"]:p["poses"][k] for k,f in data.items()
                                         if f["robot_id"]==a}) for a in ref}
            row.update(_metrics(dense,ref,len(p["components"])==1))
        report[arm]=row
    for arm,row in report.items():
        row["paired"]={k:[len(hits[arm]-hits[k]),len(hits[k]-hits[arm])]
                       for k in ("image","image_cache","graph","spatial")}
    return dict(arms=report,seal=digest(folder/"seal.json"),baseline=base["hashes"],
                new=seal["new"],pairs=seal["pairs"],seconds=seal["seconds"])


def aggregate(rows):
    if not rows:return {}
    totals={}
    for arm in rows[0]["arms"]:
        r=[v["arms"][arm] for v in rows]
        metrics={k:sum(a[k] for a in r) for k in
                 ("queries","checks","first_hits","hits","downloads","first_downloads",
                  "second_downloads","bytes","good_links")}
        for k in ("wire","first","factors","proofs"):
            acc=Counter()
            for a in r:acc.update(a[k])
            metrics[k]=dict(acc)
        if "full" in r[0]:
            team=[a["full"]["team_m"] for a in r]
            metrics.update(team_cm=None if None in team else 100*float(np.mean(team)),
                           wrong_links=sum(a["wrong_links"] for a in r),
                           paired={k:np.sum([a["paired"][k] for a in r],axis=0).tolist()
                                   for k in r[0]["paired"]})
        totals[arm]=metrics
    return totals


def score(root,out,negative,names):
    rows={n:grade(out/n,root,negative) for n in names}
    groups={"indoor":SCENES,"aria":SCENES[:2],"replica":SCENES[2:],
            **{k:[n for n in twins.CLIPS if n.endswith(k)] for k in ("hold","moving")}}
    tables={k:aggregate([rows[n] for n in ns if n in rows]) for k,ns in groups.items()}
    for k in ("indoor","moving"):
        for a,v in tables[k].items():
            print(k,a,round(v["bytes"]/1e6,3),v["hits"],v["good_links"],v["first"],
                  v.get("team_cm"),v.get("wrong_links"))
    return dict(scenes=rows,groups=tables,code=sources(),judge=digest(Path(__file__)))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for arg in ("root","out","negative"):cli.add_argument(arg,type=Path)
    cli.add_argument("--scenes",nargs="+",default=[*SCENES,*twins.CLIPS])
    cli.add_argument("--save",type=Path)
    cli.add_argument("--check",type=Path)
    args=cli.parse_args()
    res=score(args.root,args.out,args.negative,args.scenes)
    if args.save:dump(args.save,res)
    if args.check and json.loads(args.check.read_bytes())!=res:
        raise ValueError("Re-score differs")
