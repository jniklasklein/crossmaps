"""Ablation: does the supplied camera measurement lie at a sharp RGB-D optimum?

Measure competing camera translations and rotations, not object labels or
truth. This does NOT optimize, substitute an alternate pose, or write a graph.
The diagnostic monkeypatch applies only in this offline executable.
"""
import argparse
import itertools
import time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import cv2
from stress_rendezvous_field import periodic_case,saved_run
from collab_rendezvous_registration import RendezvousRegistration, _residual
import json


def _comparison(grid,target,nominal,alternate):
    # One sample per object-independent lattice cell. Compare the hypotheses
    # on IDENTICAL rays in each direction; no reward for losing overlap.
    a,dz0,l0=nominal; b,dz1,l1=_residual(grid,target,alternate)
    valid=a&b&((dz0>=-.08)|(dz1>=-.08))
    ids=grid[2][valid]; cnt=np.bincount(ids,minlength=12)
    use=cnt>=10
    if sum(use)<6 or valid.sum()<100:return None
    cost0=np.bincount(ids,weights=l0[valid],minlength=12)[use]/cnt[use]
    cost1=np.bincount(ids,weights=l1[valid],minlength=12)[use]/cnt[use]
    return float(np.mean(cost1-cost0)),float(np.mean(cost1<cost0-.008))


def local_optimum(a,ga,b,gb,T):
    # Hold in source optical coordinates around the measured optical origin.
    # A displacement of 4 cm is comparable to surface overlap tolerances.
    # Translating independently and rotating separately probes the local mode.
    I=np.linalg.inv(T)
    pa=_residual(ga,b,T);pb=_residual(gb,a,I)
    quality=[]
    for axis in range(6):
        dd=np.eye(3)[axis%3]
        signs=[]
        for direction in (-1.,1.):
            D=np.eye(4)
            if axis<3:D[:3,3]=dd*direction*.045
            else:D[:3,:3]=cv2.Rodrigues(dd*direction*np.deg2rad(1.8))[0]
            S=T@D
            ab=_comparison(ga,b,pa,S);ba=_comparison(gb,a,pb,np.linalg.inv(S))
            if None in (ab,ba):return False
            # Positive values mean alternative WORSE; a materially better
            # spatially distributed competitor in both directions is a veto.
            if max(ab[0],ba[0])<-.003 and min(ab[1],ba[1])>=.33:return False
            signs.append(min(ab[0],ba[0]))
        if axis<3:quality+=signs
    # Require local curvature in two camera directions on BOTH sides.
    return sum(min(v)>.005 for v in np.array(quality).reshape(3,2))>=2


def main(paths,expanded=False):
    base=RendezvousRegistration._audit
    def guarded(self,s,t,ws,wt,delta):
        if not base(self,s,t,ws,wt,delta):return False
        return local_optimum(s,self._grids[s['id']],t,self._grids[t['id']],np.linalg.inv(wt)@delta@ws)
    with patch.object(RendezvousRegistration,'_audit',guarded):
        for rich,both in itertools.product((False,True),repeat=2):
            print(json.dumps(dict(rich=rich,both=both,**periodic_case(both,rich))),flush=True)
        for d in paths:
            start=time.perf_counter();out=saved_run(d,expanded)
            print(json.dumps(dict(elapsed_s=round(time.perf_counter()-start,2),**out)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('runs',type=Path,nargs='*')
    p.add_argument('--all-axes',action='store_true');args=p.parse_args();main(args.runs,args.all_axes)
