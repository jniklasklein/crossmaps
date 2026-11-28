"""Offline gallery-vs-start-room ranking with a capture-prefix, other-rover candidate bank."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import zipfile

if __package__:
    from .score_separation import load_json, plain_file, member, descriptors
else:
    from score_separation import load_json, plain_file, member, descriptors
from collab_backend import Backend
from collab_retrieval import cue_strength


ARMS = ('surface_dino', 'surface_clip', 'semantic_dino_clip', 'deployed_multicue_content', 'geometry')


def rank(frames, scores, queries=('gallery_encounter', 'gallery_return')):
    """Rank identical scorable pairs for all arms. Labels never enter the scores."""
    output = {}
    for phase in queries:
        hits = {a:Counter(top1=0,top3=0) for a in ARMS}
        banks = []
        omitted = Counter()
        for q in sorted((f for f in frames if f['hold']==phase),key=lambda f:(f['stamp_ns'],f['id'])):
            pool = []
            for c in frames:
                if q['robot_id']==c['robot_id'] or c['stamp_ns']>=q['stamp_ns']:
                    continue
                if not q.get('feature_space_id') or q['feature_space_id']!=c.get('feature_space_id'):
                    omitted['mismatched_space_pairs']+=1
                    continue
                cues = scores(q,c)
                if not all(k in cues and math.isfinite(cues[k]) for k in ('dino','clip','geometry')) or not all(map(math.isfinite,cues.values())):
                    omitted['unscorable_common_pairs']+=1
                    continue
                metrics=(cues['dino'],cues['clip'],cue_strength({k:cues[k] for k in ('dino','clip')}),
                         cue_strength(cues),cues['geometry'])
                pool.append((c['id'],c['hold'] in queries,metrics))
            positives = sum(x[1] for x in pool); negatives = len(pool)-positives
            if not positives or not negatives:
                omitted['queries_without_positive' if not positives else 'queries_without_negative']+=1
                continue
            banks.append((positives,negatives))
            for index,arm in enumerate(ARMS):
                ordered = sorted(pool,key=lambda x:(-x[2][index],x[0]))
                hits[arm]['top1']+=int(ordered[0][1])
                hits[arm]['top3']+=int(any(t[1] for t in ordered[:3]))
        output[phase]=dict(eligible_queries=len(banks),eligible_positives=sum(n for n,_ in banks),
            eligible_negatives=sum(n for _,n in banks),positives_per_query=span([n for n,_ in banks]),
            negatives_per_query=span([n for _,n in banks]),omitted=dict(omitted),hits=hits)
    return output


def span(values):
    return [min(values),max(values)] if values else None


def run(recording):
    ev=recording/'evidence'; report=load_json(ev/'evaluation.json',1024**2); b=report['benchmark']
    if (b.get('scenario_id')!='twin_rooms_v1' or report['run_id']!=b['run_id'] or
            b.get('status')!='completed' or report.get('status')!='ready' or not b['protocol_clean'] or
            not b['complete_telemetry'] or recording.name!='benchmark-'+b['run_id']):
        raise ValueError("Expected one named, completed and scored twin-room benchmark")
    state=load_json(ev/'state.json',32*1024**2); frames=[]; seen=set()
    holds=[w for w in b['windows'] if w['kind'] in ('rendezvous','alias_negative') and w['status']=='closed']
    if ([w['id'] for w in holds]!=['twin_rooms','gallery_encounter','gallery_return'] or
            set(state['robots'])!={'rover_a','rover_b'} or set(state['robots'].values())!=set(state['sessions'])):
        raise ValueError("Unexpected stations or session inventory")
    for robot,s in state['robots'].items():
        session=state['sessions'][s]
        if len(session['keyframe_ids'])>2048: raise ValueError("Oversized index")
        for key in session['keyframe_ids']:
            if not re.fullmatch('[a-f0-9]{20}',key) or key in seen: raise ValueError("Invalid or duplicate ID")
            seen.add(key); path=ev/f'frame-{key}.npz'; plain_file(path,32*1024**2)
            with zipfile.ZipFile(path) as archive: meta=member(archive,'metadata',metadata=True)
            if (meta['id'],meta['robot_id'],meta['source_id'],meta['session_id'])!=(key,robot,s,session['session_id']):
                raise ValueError("Frame identity mismatch")
            period=next((w['id'] for w in holds if w['start_ns']<=meta['stamp_ns']<=w['end_ns']),None)
            if period is None: continue
            if len(frames)>=128: raise ValueError("Labeled frame budget exceeded")
            frames.append({**descriptors(ev,meta),**{k:meta[k] for k in ('id','robot_id','stamp_ns','feature_space_id')},'hold':period})
    scorer=Backend({'retrieval_mode':'multicue'})
    return dict(run_id=b['run_id'],conditions=b['experiment'],labeled_frames=dict(Counter(f['hold'] for f in frames)),
                results=rank(frames,scorer._scores))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recordings',nargs='+',type=Path)
    args=parser.parse_args()
    print(json.dumps(dict(schema=1,runs=[run(r) for r in args.recordings],
        scoring='DINO and CLIP are top-3 mean pairwise surface similarities; semantic_dino_clip applies 0.5*max+0.5*mean to those two. '
                'Deployed multicue uses the same aggregation over all available cues, before coverage penalties. Geometry is the deployed shape score.',
        scope='Top-k hit: at least one other-rover gallery positive in first k. Only strictly earlier captured stationary frames from the other rover: '
              'twin rooms are gallery-query negatives; either gallery encounter gives positives. Both classes required; equal scores sort by ID. '
              'These are repeated held captures with few negative distractors; transit, ingest timing, exploration, verification, and decisions are excluded. '
              'Does not measure cross-twin false positives for start-room queries, deployment recall or ordinary-room generalization.'),indent=2))
