"""Shadow test on archived RGB-D loops, with simulated color cast as a control.

Does *one* multiplicative cross-camera white balance explain every measured
region? Look for two spatially distributed groups of mutually inconsistent
relative paint colors instead of assuming that either camera is calibrated
like the other. No geometry fit, category, known room color, or GT is used.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np

from appearance_audit import stress
from collab_backend import Backend
from collab_material_evidence import contradiction


def audit(evidence):
    # Read old decisions for a fixed edge inventory; this is not a new mapping run.
    backend=Backend.replay(evidence)
    ref=json.loads((evidence/'evaluation.json').read_bytes())
    windows=ref.get('benchmark',{}).get('windows',[])
    result={k:Counter() for k in ('original','color_cast','foreground','exposure')}; details=[]; costs=[]
    for e in backend.constraints.values():
        if e['kind']!='loop' or e.get('T_targetcamera_sourcecamera') is None:continue
        a,b=[backend.keyframes[e[k]] for k in ('target_frame','source_frame')]
        common=next((w for w in windows if all(w['start_ns']<=f['stamp_ns']<=w['end_ns'] for f in (a,b))),{})
        for kind,count in result.items():
            altered=stress(a,kind); measured=np.asarray(e['T_targetcamera_sourcecamera'])
            start=time.process_time()
            flag=contradiction(altered,b,measured)
            if kind=='original':costs.append(1000*(time.process_time()-start))
            for scope in ('all',common.get('kind','outside_same_hold'),*(['active'] if e.get('active') else [])):
                count[scope]+=1;count['flagged_'+scope]+=int(flag)
            if kind=='original':details.append(dict(id=e['id'],flag=bool(flag),common_hold=common.get('id'),active=bool(e.get('active'))))
    return dict(scope='stored measurements only; a non-flag is not confirmation',counts=result,edges=details,
                original_check_cpu_ms=({'n':len(costs),'median':float(np.median(costs)),'p95':float(np.quantile(costs,.95))} if costs else None))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('evidence',type=Path);p.add_argument('--out',type=Path)
    a=p.parse_args();report=audit(a.evidence)
    if a.out:
        with a.out.open('x') as out:json.dump(report,out,indent=2,allow_nan=False);out.write('\n')
    print(json.dumps(report['counts']))
