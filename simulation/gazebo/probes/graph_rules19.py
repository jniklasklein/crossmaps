"""E19. Sensor-only decisions; all estimates in canonical b-to-a direction."""
from itertools import combinations
import json

import numpy as np

from full_rescue_score import load, masks
from graph_proposal19 import local_graphs
from mv_roman_landmarks import fit


def triangles(a,b,T):
    """Two vertex-disjoint, non-collinear triangles predict the same centres."""
    groups = []
    for ids in combinations(range(len(a)),3):
        x,y = b[list(ids)],a[list(ids)]
        if min(np.linalg.svd(p-p.mean(0),compute_uv=False)[1]/np.sqrt(3) for p in (x,y))<.4:
            continue
        if min(np.linalg.norm(p[:,None]-p,axis=-1).max() for p in (x,y))<8.:
            continue
        R,t = fit(x[:,:2],y[:,:2])
        r,c = T[:2,:2],T[:2,3]
        if (np.trace(R@r.T)<2*np.cos(np.deg2rad(3))
                or max(np.linalg.norm(t-c),np.linalg.norm(R.T@t-r.T@c))>.18):
            continue
        if any(s.isdisjoint(ids) for s in groups):
            return True
        groups.append(set(ids))
    return False


def transform(row):
    c,s,x,y,z = row[:5]
    return np.array([[c,-s,0,x],[s,c,0,y],[0,0,1,z],[0,0,0,1]])


def evidence(path,bank,mode):
    with np.load(path,allow_pickle=False) as data:
        if (data['mode'].item()!=mode or json.loads(data['hashes'].item())!=bank.hashes
                or not np.array_equal(data['indices'],bank.indices)
                or data['flags'].shape!=(len(bank.indices),1) or data['flags'].dtype!=bool):
            raise ValueError('Different evidence: '+mode)
        return data['flags'][:,0]


def quality(row):
    n,score,rival,width,rmse,shift = row[5:11]
    return n>=5 and width>=.4 and score>=1.2*rival and rmse<=.18


def models(folder,bank,name):
    with np.load(folder/(name+'.npz'),allow_pickle=False) as data:
        if (json.loads(data['hashes'].item())!=bank.hashes
                or data['radius'].item()!=(15 if name=='local' else 30)
                or data['elevation'].item()!=(name in ('local','regional'))
                or bool(data.get('untyped',False))!=(name=='untyped')
                or data['models'].shape!=(len(data['rows']),51)
                or not np.isfinite(data['models']).all()
                or not np.all(np.diff(data['rows'])>0)
                or not np.all((data['rows']>=0)&(data['rows']<len(bank.keys)))):
            raise ValueError('Different graph bank')
        return dict(zip(data['rows'],data['models'])),data['ids']


def seed_arms(bank,flags,structure,neighbours):
    veto,_,sequence = load(bank,flags,'views')
    parts, = load(bank,flags,'parts')
    texture,distinctive,close = load(bank,flags,'texture')
    retained = masks(veto,sequence,parts,texture,distinctive,close)['close_dino']
    base = dict.fromkeys(np.flatnonzero(bank.original))
    base.update(dict.fromkeys(bank.indices[retained]))
    base = {i:bank.raw[i] for i in base}
    arms = {'e18':base}
    for name,file in [('structure',structure),('neighbours',neighbours)]:
        ids = bank.indices[evidence(file,bank,name) & ~veto]
        arms[name] = {**base,**{i:bank.raw[i] for i in ids}}
    return arms


def rigid(x,y):
    lengths = lambda p: np.linalg.norm(p[:,None]-p,axis=-1)
    return np.max(np.abs(lengths(x)-lengths(y)))<=.18


def graph_arms(bank,job,folder,arms,depth_cache):
    """No label filtering, including when a centre lacks a reference pose."""
    from graph_structure19 import Structure
    witness = Structure(job,depth_cache)
    keys = {k:i for i,k in enumerate(bank.centres)}
    sources, scores = {}, {}
    exact,central,caps,untyped,short = set(),set(),set(),set(),set()
    for mode in ('local','flat','regional','untyped'):
        rows,ids = models(folder,bank,mode)
        graphs,owners = local_graphs(bank,job,15 if mode=='local' else 30)
        for i,group in enumerate(owners):
            if not np.array_equal(ids[i,:len(group)],group):
                raise ValueError('Different graph nodes')
        tests = {mode+s:arms['e18'].copy() for s in ('_quality','','_triangles','_depth')}
        tracks,rank = {},{}
        for idx,row in rows.items():
            if not quality(row):
                continue
            a,b = bank.keys[idx]
            i,j = keys[a],keys[b]
            corr = row[11:].astype(int)
            left = np.flatnonzero(corr>=0)
            right = corr[left]
            if (len(left)!=row[5] or len(set(right))!=len(left)
                    or left.max()>=len(graphs[i]) or right.max()>=len(graphs[j])):
                raise ValueError('Invalid correspondences')
            tracks[idx] = set(ids[i,left]),set(ids[j,right])
            rank[idx] = row[6]
            T = transform(row)
            tests[mode+'_quality'].setdefault(idx,T)
            if mode in ('flat','untyped','local') and row[10]<=.18:
                x,y = graphs[i][left,:2],graphs[j][right,:2]
                if rigid(x,y):
                    if mode=='flat':
                        exact.add(idx)
                        if rigid(np.c_[x,graphs[i][left,4]],np.c_[y,graphs[j][right,4]]):
                            caps.add(idx)
                        if np.any((np.linalg.norm(x,axis=1)<15)&(np.linalg.norm(y,axis=1)<15)):
                            central.add(idx)
                    elif row[6]-row[7]>1.:
                        (untyped if mode=='untyped' else short).add(idx)
            if mode=='untyped' or len(left)<6 or row[10]>.18:
                continue
            tests[mode].setdefault(idx,T)
            if triangles(graphs[i][left,:2],graphs[j][right,:2],T):
                tests[mode+'_triangles'].setdefault(idx,T)
            # Structural witness evaluates the horizontal component only.
            planar = T.copy()
            planar[2,3] = 0.
            if witness.assess(a,b,planar)['ok']:
                tests[mode+'_depth'].setdefault(idx,T)
        if mode=='local':
            tests['short'] = {i:T for i,T in tests['local_quality'].items()
                              if i in arms['e18'] or i in short}
        if mode=='untyped':
            tests = {'position':{i:T for i,T in tests['untyped_quality'].items()
                                 if i in arms['e18'] or i in untyped}}
        for key in tests:
            sources[key],scores[key] = tracks,rank
        arms.update(tests)
    with np.load(folder/'context.npz',allow_pickle=False) as data:
        rows,_ = models(folder,bank,'flat')
        ids = [i for i,r in rows.items() if quality(r)]
        if (json.loads(data['hashes'].item())!=bank.hashes or
                not np.array_equal(ids,data['indices']) or data['flags'].dtype!=bool or
                data['flags'].shape!=(len(ids),)):
            raise ValueError('Different context candidates')
        keep = set(data['indices'][data['flags']])
    for base,key in [('flat_quality','wide'),('flat','wide_stable'),('flat_triangles','wide_triangles')]:
        arms[key] = {i:T for i,T in arms[base].items() if i in arms['e18'] or i in keep}
        sources[key],scores[key] = sources[base],scores[base]
    # Each node contributes at most one unit to the score. Require the
    # advantage over the best enumerated rival to survive losing that much.
    margin = {i for i in exact if rows[i][6]-rows[i][7]>1.}
    for key,valid in [('rigid',exact),('central',central),('disjoint',exact & arms['neighbours'].keys()),
                      ('margin',margin),('caps',margin & caps)]:
        arms[key] = {i:T for i,T in arms['flat_quality'].items() if i in arms['e18'] or i in valid}
        sources[key],scores[key] = sources['flat'],scores['flat']
    return sources,scores
