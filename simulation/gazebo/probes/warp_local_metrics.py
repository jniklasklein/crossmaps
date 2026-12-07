"""Sparse, capture-time local ownership metrics for identical measured surfaces.

Do not treat these as dense mask IoU, or as the stability of a later merged
graph. Multiple valid IDs on one GT object count as fragmentation; they do not
give the object multiple votes in the adjacent-view continuity denominator.
"""
from collections import Counter, defaultdict


def local_score(cohort, frames):
    owners={(f['id'],str(s['local_id'])):s['entity_id'] for f in frames for s in f['surfaces']}
    tracks=defaultdict(set)
    for r in cohort['rows']:
        if r['kind']!='object' or r['truth'] is None:continue
        owner=owners[r['frame'],str(r['raw_sid'])]
        if owner is not None:tracks[r['frame'],r['truth']].add(str(owner))
    last={}; stats={name:Counter() for name in ('all','furnishings','structure')}
    for f in frames:
        robot,fid,session=f['robot_id'],f['id'],f['session_id']
        prev=last.get((robot,session))
        vis=cohort['visibility'][robot][fid]
        for obj in vis:
            cur=tracks[fid,obj]
            for kind in ('all','structure' if obj.startswith('architecture/') else 'furnishings'):
                c=stats[kind]
                c['visible_object_views']+=1
                c['owned_object_views']+=bool(cur)
                c['multi_id_views']+=len(cur)>1
                if prev is None or obj not in cohort['visibility'][robot][prev]:continue
                other=tracks[prev,obj]
                c['adjacent_visible_opportunities']+=1
                if cur and other:
                    c['owned_at_both']+=1
                    c['no_common_id']+=not bool(cur & other)
                    c['common_id']+=bool(cur & other)
                else:c['missing_one_or_both']+=1
        last[robot,session]=fid
    fields=('visible_object_views','owned_object_views','multi_id_views','adjacent_visible_opportunities',
            'owned_at_both','common_id','no_common_id','missing_one_or_both')
    return {k:{x:c[x] for x in fields} for k,c in stats.items()}
