"""Whole-maze shared identity score, after prediction; no object/room labels enter the mapper."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from score_entities import BACKGROUND, POLICY
from score_owner_conversion import conversion, trusted


FURNISHED = ('south_archive_counter', 'east_dispatch_dock', 'reading_nook', 'pump_gallery', 'tile_atrium')
STRUCTURE = ('architecture/floor', 'architecture/wall')


def zone(name):
    """Annotation location, not the camera's location. Each physical wall keeps its own GT ID."""
    if name.startswith('architecture/'):
        return '/'.join(name.split('/')[:2])
    model = name.split('/')[0]
    return 'tile_atrium' if model == 'atrium_rubber_plant' else model


def rate(n, d):
    return n / d if d else None


def scoring_route_manifest(clip, manifest):
    """Bind the unabridged native drive receipt, after prediction; never derive input from GT."""
    if manifest.get('mode')!='isolated_gazebo_whole_maze':return manifest
    from sample_maze_bursts import paired, verify_route
    ticks=paired(manifest)
    windows,profile,receipt=verify_route(clip,manifest)
    for r,rows in manifest['robots'].items():
        if not all((clip/row['path']).is_file() and (clip/'evaluation'/row['path']).is_file() for row in rows):
            raise ValueError(f'Native exposure or graded counterpart missing for {r}')
        expected={str(t)+'.npz' for t in ticks}
        if any({p.name for p in directory.glob('*.npz')}!=expected
               for directory in (clip/r,clip/'evaluation'/r)):
            raise ValueError('Native manifest does not cover the complete on-disk exposure inventory')
    return dict(manifest,route_windows=windows,route_profile=profile,route_status='completed',
                native_receipt_sha256=receipt,native_pair_count=len(ticks),
                source_gaps={r:{'count':len(ticks)} for r in manifest['robots']})


def totals(rows):
    rows = list(rows)
    states = Counter(row['final_state'] for row in rows)
    local = sum(all(c > 0 for c in row['final_owners']) for row in rows)
    return dict(jointly_visible=len(rows), bilateral_local=local, clean_shared=states['shared'],
                conflicting_common_group=states['conflicting_group'],
                without_common_group=sum(states[k] for k in ('neither_local','one_local','both_local')),
                neither_local=states['neither_local'], one_local=states['one_local'],
                bilateral_local_without_common_group=states['both_local'],
                shared_recall=rate(states['shared'], len(rows)), local_recall=rate(local, len(rows)),
                shared_given_bilateral_local=rate(states['shared'], local))


def route_scope(route, stamps):
    """A completed drive is not evidence that the supplied clip spans that drive."""
    route = route or {}
    windows = route.get('route_windows') or []
    status = route.get('route_status')
    if not windows:
        return dict(primary_eligible=False, reason='no_completed_source_route_evidence', status=status)
    from maze_world import ROUTE_VARIANTS, itinerary
    profile = route.get('route_profile')
    if profile not in ROUTE_VARIANTS:
        return dict(primary_eligible=False, reason='unverified_maze_route_profile', status=status)
    plan = itinerary(profile)
    unique = {w['id']:w for w in windows}
    if len(unique) != len(windows):
        raise ValueError('Duplicate route windows')
    bounds = [(w.get('start_ns'), w.get('end_ns')) for w in windows]
    valid = all(isinstance(s,int) and isinstance(e,int) and e>=s for s,e in bounds)
    if not valid:
        return dict(primary_eligible=False, reason='missing_or_invalid_window_bounds', status=status)
    required = {'separate_starts','reading_nook','pump_gallery','tile_atrium'}
    # Include any later scored revisit, not just the first three rendezvous.
    required.update(w['id'] for w in windows if w['kind']=='rendezvous')
    checks = {name:{r:sum(unique[name]['start_ns']<=t<=unique[name]['end_ns'] for t in values)
                    for r,values in sorted(stamps.items())} for name in sorted(required & unique.keys())}
    complete_plan = [(w['id'],w['kind']) for w in plan]==[(w['id'],w['kind']) for w in windows]
    inventory = {r:stats.get('count') for r,stats in route.get('source_gaps',{}).items()}
    mode=route.get('mode')
    counts_match=inventory=={r:len(ts) for r,ts in stamps.items()}
    complete_source = mode=='whole_maze_retained_keyframes' and counts_match
    complete_native = (mode=='isolated_gazebo_whole_maze' and counts_match and len(stamps)==2 and
                       len(route.get('native_receipt_sha256',''))==64 and
                       route.get('native_pair_count',0)>0 and
                       all(len(ts)==route['native_pair_count'] for ts in stamps.values()) and
                       len({tuple(sorted(ts)) for ts in stamps.values()})==1)
    complete_bursts = False
    if mode=='isolated_gazebo_whole_maze_systematic_bursts' and counts_match and len(stamps)==2:
        # A systematic sample can span a full traversal without being all exposures.
        # The GT-free upstream sampler verifies the first available exposures, or
        # missing exposures, against the source stream; check its receipt here.
        stats=route.get('sampling_stats',{})
        a,b=(sorted(ts) for ts in stamps.values())
        complete_bursts=bool(a and a==b and
                             len(a)==stats.get('selected_pairs') and len(a)<=stats.get('source_pairs',0) and
                             stats.get('bins',0)>0 and 0<=stats.get('empty_bins',-1)<stats['bins'] and
                             len(a)<=3*(stats['bins']-stats['empty_bins']) and
                             len(route.get('source_manifest_sha256',''))==64 and
                             len(route.get('evaluation',{}).get('sampling_sha256',''))==64)
    ok = (complete_plan and (complete_source or complete_bursts or complete_native) and
          set(stamps)=={'rover_a','rover_b'} and status=='completed' and
          required.issubset(unique) and all(w.get('completed') is True for w in windows) and
          all(all(counts.values()) for counts in checks.values()) and
          all(windows[i]['end_ns']<=windows[i+1]['start_ns'] for i in range(len(windows)-1)))
    return dict(primary_eligible=bool(ok), status=status, route_profile=profile, sampling_mode=mode,
                **({'complete_native_exposure_inventory':complete_native,
                    'native_pair_count':route.get('native_pair_count'),'native_receipt_sha256':route.get('native_receipt_sha256')}
                    if mode=='isolated_gazebo_whole_maze' else {}),
                entire_planned_itinerary_completed=complete_plan and status=='completed' and all(w.get('completed') is True for w in windows),
                complete_frozen_source_inventory=complete_source, systematic_burst_inventory_verified=complete_bursts,
                required_windows=sorted(required),
                required_window_capture_counts=checks,
                reason='completed_route_and_both_sources_sampled_at_start_and_each_meeting' if ok
                       else 'incomplete_route_or_required_camera_coverage')


def view_score(order, robots, visible, measured, registry_votes, steps, periods=None):
    """One current object sighting gets at most one hit; never borrow a later membership or vote."""
    rovers = set(robots.values())
    if len(rovers)!=2 or [fid for fid,_ in steps]!=list(order) or len(set(order))!=len(order):
        raise ValueError('Need two sources and exactly one ordered ledger step per capture')
    seen = defaultdict(set)
    votes, sources, memberships = defaultdict(Counter), {}, {}
    by_name, by_robot = defaultdict(Counter), defaultdict(Counter)
    pre_peer = Counter()
    previous, continuity = {}, Counter()
    by_period=defaultdict(Counter)
    for fid, changes in steps:
        robot = robots[fid]
        peer, = rovers-{robot}
        current = set(visible[robot][fid])-{None, BACKGROUND}
        pre_peer[robot] += len(current-seen[peer])
        for owner, name in registry_votes.get(fid, {}).items():
            if sources.setdefault(owner,robot)!=robot:
                raise ValueError('One measured owner belongs to two sources')
            votes[owner][name] += 1
        for owner, group in changes:
            if group is None:
                del memberships[owner]
            else:
                memberships[owner] = group
        truth = {u:trusted(v) for u,v in votes.items()}
        grouped = defaultdict(lambda:defaultdict(set))
        for u,g in memberships.items():
            if truth.get(u) is not None:
                grouped[g][truth[u]].add(sources[u])
        for name in current & seen[peer]:
            # A member must measure THIS instance in THIS view. A map group for the
            # right object elsewhere does not turn an otherwise local observation into a hit.
            owners = [u for u,n in measured.get(fid,{}).items() if n==name]
            gids = {memberships[u] for u in owners if u in memberships}
            judged = {g for g in gids if set(grouped[g])=={name} and grouped[g][name]==rovers
                      and any(memberships.get(u)==g and truth.get(u)==name for u in owners)}
            wrong = {g for g in gids if set(grouped[g])-{name}}
            state = ('conflicting_published_support' if wrong else 'clean_shared' if judged else
                     'unknown_published_support' if gids else 'local_only' if owners else 'no_named_measurement')
            by_name[name][state] += 1
            by_robot[robot][state] += 1
            if periods is not None: by_period[periods[fid]][state]+=1
            clean_ids=judged if state=='clean_shared' else set()
            key=robot,name
            if key in previous:
                before=previous[key]
                category=('retained_common_id' if clean_ids & before else
                          'changed_without_common_id' if clean_ids and before else
                          'lost_clean_id' if before else 'gained_clean_id' if clean_ids else 'neither_has_clean_id')
                continuity[category]+=1
            previous[key]=clean_ids
        seen[robot].update(current)

    def summary(counter):
        n = sum(counter.values())
        return dict(eligible_instance_views=n, clean_shared=counter['clean_shared'],
                    conflicting_published_support=counter['conflicting_published_support'],
                    unknown_published_support=counter['unknown_published_support'],
                    local_only=counter['local_only'], no_named_measurement=counter['no_named_measurement'],
                    coverage=rate(counter['clean_shared'], n))

    zone_views = defaultdict(Counter)
    for name,c in by_name.items(): zone_views[zone(name)].update(c)
    return dict(global_views=summary(sum(by_robot.values(), Counter())),
                before_first_peer_sighting_excluded=dict(sorted(pre_peer.items())),
                repeated_sightings=dict(transitions=sum(continuity.values()),
                    **{k:continuity[k] for k in ('retained_common_id','changed_without_common_id','lost_clean_id',
                                                  'gained_clean_id','neither_has_clean_id')}),
                by_rover={r:summary(by_robot[r]) for r in sorted(rovers)},
                by_route_period={p:summary(by_period[p]) for p in dict.fromkeys((periods or {}).values())},
                by_object_zone={z:summary(c) for z,c in sorted(zone_views.items())},
                by_object={n:summary(c) for n,c in sorted(by_name.items())})


def build(strict, roster, views, scope):
    objects = strict['objects']
    if strict['jointly_visible']!=len(objects):
        raise ValueError('Expected once per jointly visible physical instance')
    zones = {z:totals(row for n,row in objects.items() if zone(n)==z)
             for z in sorted(set(FURNISHED+STRUCTURE)|{zone(name) for name in objects})}
    def macro(keys):
        members = [z for z in keys if zones[z]['jointly_visible']]
        return dict(represented=members, not_represented=[z for z in keys if z not in members],
                    mean_shared_recall=rate(sum(zones[z]['shared_recall'] for z in members),len(members)))
    counts = roster['counts']
    return dict(schema=1, scope=scope, global_objects=totals(objects.values()), by_object_zone=zones,
                macro_furnished_zones=macro(FURNISHED), macro_all_represented_strata=macro(sorted(zones)),
                object_end_state={n:row['final_state'] for n,row in sorted(objects.items())},
                terminal_published_groups=dict(agreeing=counts.get('both_agree',0),
                    wrong=counts.get('conflicting',0), unknown=counts.get('insufficient_labels',0),
                    judged_precision=rate(counts.get('both_agree',0),counts.get('both_agree',0)+counts.get('conflicting',0)),
                    details=roster['groups']), causal_instance_views=views)


def grade(order, robots, visible, measured, registry_votes, steps, strict, roster, route, stamps, *,
          prominent=None, modeled=None):
    scope=route_scope(route, stamps)
    periods=None
    windows=(route or {}).get('route_windows')
    if windows and scope.get('entire_planned_itinerary_completed'):
        seq={r:iter(ts) for r,ts in stamps.items()}
        def period(t):
            for w in windows:
                if t<w['start_ns']:return 'drive_to/'+w['id']
                if t<=w['end_ns']:return 'dwell/'+w['id']
            return 'after_finish/parked'
        periods={fid:period(next(seq[robots[fid]])) for fid in order}
        if any(list(values) for values in seq.values()): raise ValueError('Capture/time inventory differs')
    report=build(strict, roster, view_score(order, robots, visible, measured, registry_votes, steps, periods),scope)
    exclusions={None,BACKGROUND}
    seen={r:set().union(*v.values())-exclusions for r,v in visible.items()}
    joint=set.intersection(*seen.values())
    if joint!=set(strict['objects']): raise ValueError('Mismatch in object visibility cohort')
    report['visibility_inventory']=dict(modeled_physical_instances=modeled,
        seen_on_either=len(set.union(*seen.values())), seen_by_rover={r:len(s) for r,s in sorted(seen.items())},
        only_seen_by={r:sorted(s-joint) for r,s in sorted(seen.items())}, jointly_visible=len(joint))
    if prominent is not None:
        close=set.intersection(*(set().union(*v.values())-exclusions for v in prominent.values()))
        if not close<=joint: raise ValueError('Prominence cannot expand the visible cohort')
        report['prominent_on_both']=dict(fraction_of_decimated_image=POLICY['prominent_fraction'],
            global_objects=totals(strict['objects'][n] for n in close),
            by_object_zone={z:totals(strict['objects'][n] for n in close if zone(n)==z)
                            for z in report['by_object_zone']})
    return report


def recorded(path):
    """No map replay or fresh proposals; evaluate the saved, hash-bound publication at each capture."""
    from replay_part_links import load_inputs
    from score_entities import load_cohort
    from score_scene_graph import node_names, observation_votes, validated_scene_history
    from preassign_shared import classify_roster
    from collab_replay_cutoff import NAME, LIMIT
    _, frames, _ = load_inputs(path)
    order = [f['id'] for f in frames]
    robots = {f['id']:f['robot_id'] for f in frames}
    frozen = json.loads((path/'probe-keyframe-truth.json').read_bytes())
    cutoff = path/NAME
    if cutoff.is_symlink() or cutoff.stat().st_size>LIMIT:
        raise ValueError('Invalid estimator cutoff')
    raw = cutoff.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest!=frozen['estimator_cutoff_sha256']: raise ValueError('Cutoff changed')
    steps, error = validated_scene_history(json.loads(raw), path.name, order)
    if steps is None: raise ValueError(f'No recorded publication history: {error}')
    route_data = (path/'route.json').read_bytes()
    route = json.loads(route_data)
    if route['run_id']!=path.name or route['scenario_id']!='rendezvous_maze_v1':
        raise ValueError('Route not bound to this maze recording')
    cohort = load_cohort(path,physical_surfaces=True,include_point_votes=True)
    votes = {fid:node_names(v) for fid,v in observation_votes(cohort, frames).items()}
    for fid in order: votes.setdefault(fid,{})
    visible = cohort['visibility']
    strict = conversion(order, robots, visible, votes, steps)
    roster = classify_roster(order, votes, steps, robots)
    stamps = {r:[f['stamp_ns'] for f in frames if f['robot_id']==r] for r in set(robots.values())}
    experiment=json.loads((path/'experiment.json').read_bytes())
    if experiment['run_id']!=path.name: raise ValueError('Route profile belongs to a different recording')
    result = grade(order, robots, visible, votes, votes, steps, strict, roster,
                   dict(route_status=route['status'],route_windows=route['windows'],
                        route_profile=experiment['route_variant'],mode='whole_maze_retained_keyframes',
                        source_gaps={r:{'count':sum(v['robot']==r for v in frozen['frames'].values())}
                                     for r in stamps}),
                   stamps,prominent=cohort['prominent'],modeled=cohort['modeled_objects'])
    return dict(run=path.name, captures=len(order), estimator_cutoff_sha256=digest,
                route_sha256=hashlib.sha256(route_data).hexdigest(),
                capture_order_sha256=hashlib.sha256(json.dumps(order,separators=(',',':')).encode()).hexdigest(),
                source='recorded_post_capture_publication_at_retained_keyframes', observation_policy=POLICY,
                **result)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('--output',type=Path)
    args = p.parse_args()
    value = json.dumps(recorded(args.run.resolve()),indent=2,allow_nan=False)+'\n'
    if args.output:
        with args.output.open('x') as out: out.write(value)
    else:
        print(value,end='')
