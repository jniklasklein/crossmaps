"""Posthoc judge of a fixed atrium-trained policy in the separate pump room.

The policy and Fleet do not consume these names or labels. Use only after
running replay_contrast_witness.py to completion on the pump transfer clip.
"""
import argparse
import json
from pathlib import Path

from score_preassignment_dense import local
from score_redesign_control import sha,verify_archive


def report(clip,stock,contrast,archive):
    p=json.loads((contrast/'comparison.json').read_bytes())
    generation=json.loads((contrast/'generation.json').read_bytes())
    manifest=json.loads((clip/'manifest.json').read_bytes())
    if manifest.get('route_profile')!='redesign-pump' or not generation['joint_history']:
        raise ValueError('Expected independently captured pump route and unchanged contrast policy')
    if sha(clip/'manifest.json')!=generation['manifest_sha256']:
        raise ValueError('Wrong clip for the comparison')
    ids={v for v in manifest['evaluation']['instances'].values() if v.startswith('pump_gallery/')}
    if not {f'pump_gallery/reservoir_{i}' for i in range(3)}<=ids:
        raise ValueError('Missing independently named vessel geometry')
    stats={}
    for arm,base in [('control',stock/'control'),('contrast',contrast)]:
        r=p[arm]
        # Reuse the prespecified local judge verbatim except for the target
        # set: vessels in this room in place of the terracotta pots in the atrium.
        l=local(clip,base,neighbor_prefix='pump_gallery/reservoir_')
        s=l['neighbor']
        stats[arm]=dict(clean_local_by_class=l['by_class'],clean_gallery_object_views={
            name:[v['clean_owned'],v['visible_frames']] for name,v in sorted(l['focus'].items())},
            vessel_pairs=l['lifetime_pure_pot_pairs']['visible_pot_pairs'],
            clean_separate_vessel_pairs=l['lifetime_pure_pot_pairs']['distinct_and_lifetime_pure'],
            vessel_minority_pixels=s.get('minority_pot_pixels_under_mixed_owner',0),
            visible_vessel_pixels=s.get('true_pot_pixels',0),
            jointly_visible=r['shared']['jointly_visible'],
            final_states={k:v['final_state'] for k,v in sorted(r['shared']['objects'].items())},
            judged_groups=r['judged_groups'],correct_members=r['linked_members'],
            retained=len(r['retained_capture_ids']),retained_bytes=r['retained_bytes'],
            confirmed_loops=r['confirmed_loops'],pose=r['pose'])
    first=stats['control'];last=stats['contrast']
    if set(first['final_states'])!=set(last['final_states']):
        raise ValueError('Unequal ground-truth denominator')
    sources=[x['path'] for rows in manifest['robots'].values() for x in rows]
    return dict(schema=1,route=manifest['route_profile'],manifest_sha256=generation['manifest_sha256'],
                world_sha256=manifest['world_sha256'],archive=verify_archive(archive,clip,sources),
                captures=len(sources),policy_source_sha256=sha(Path(__file__).resolve().parents[3]/
                    'crossmaps_dino_experimental/collab_contrast_witness.py'),
                same_retained_ids=p['control']['retained_capture_ids']==p['contrast']['retained_capture_ids'],
                generation=generation,arms=stats,
                scope='New 3 Hz trajectory in the Pump Gallery, not an additional atrium split. Unchanged native cold mapper; treatment reuses native RGB-D, masks, dense DINO and measured local poses. Geometric truth and instance labels only evaluate. No tank/room names used in prediction. Unjudgeable groups are not correct matches.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('clip','stock','contrast','archive','out'):
        parser.add_argument(name,type=Path)
    a=parser.parse_args()
    result=report(a.clip,a.stock,a.contrast,a.archive)
    with a.out.open('x') as out:
        json.dump(result,out,sort_keys=True,indent=2,allow_nan=False);out.write('\n')
