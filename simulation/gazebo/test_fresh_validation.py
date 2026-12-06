"""A withheld shared membership is a loss; it is not a local-ID change."""
import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).parent/'baselines/maze-v1-fresh-validation'))
from trace_revisit import trace
from summarize import compare_furnishings, visible_furnishings


def test_furnishing_comparison_uses_one_physical_cohort_per_pair():
    entry=lambda names,found:{'terminal_whole_ids':{'visible_furnishing_names':names,'confirmed_furnishings':found}}
    book='reading_nook/book_0'; crate='tile_atrium/crate'
    result=compare_furnishings(entry([book,crate,'old-only'],[book,'old-only']),
                               entry([book,crate,'new-only'],[book,crate,'new-only']))
    assert result['groups']['all']=={'eligible':2,'before':1,'after':2}
    assert result['groups']['other_furnishings']=={'eligible':1,'before':0,'after':1}
    assert result['gained']==[crate] and result['lost']==[]
    e={'local':{'A':{'objects':{crate:{'visible_views':1}}},'B':{'objects':{crate:{'visible_views':3}}}}}
    assert visible_furnishings(e,1,[crate])==[crate]
    assert visible_furnishings(e,3,[crate]) is None
    assert visible_furnishings(e,1,['not-visible']) is None


def test_actual_revisit_uses_captured_membership_and_checks_cutoff(tmp_path):
    stamps={str(i):['source','submap',i] for i in range(4)}
    on=[['localA','shared'],['localB','shared']];off=[['localA',None],['localB',None]]
    cutoff=dict(run_id=tmp_path.name,frames=stamps,scene_owner_history={'steps':[['0',on],['1',[]],['2',off],['3',on]]})
    raw=json.dumps(cutoff).encode()
    local={'id_retained':True}
    case=dict(qualified_both=True,shared_retention={'actual_scene_graph':{'before_shared_ids':['shared'],'state':'lost_shared'}},
              by_source={'a':{'before':'0','after':'2','raw_local':local},'b':{'before':'1','after':'3','raw_local':local}})
    graph=dict(run_id=tmp_path.name,cutoff_sha256=hashlib.sha256(raw).hexdigest(),
               actual_scene_shared_at_capture={},atrium_revisit={'targets':{'crate':case}})
    p=tmp_path/'probe-estimator-cutoff.json'
    p.write_bytes(raw)
    (tmp_path/'scene-graph-evaluation.json').write_text(json.dumps(graph))
    timeline=trace(tmp_path)['initial_common_ids']['crate:shared']
    assert timeline['withdrawals']==timeline['reinstatements']==1 and timeline['terminal_same_members'] is True
    assert timeline['timeline'][2]['active_members']==[] and timeline['raw_local']['a']['id_retained']
    p.write_bytes(raw+b' ')
    with pytest.raises(ValueError,match='Wrong frozen'):trace(tmp_path)
