from collab_shared_ids import shared_identity_counts


def test_only_bilateral_supported_ids_are_scored_and_aliases_are_not_an_extra_shared_object():
    assert shared_identity_counts({'a':{'0':'crate','3':'crate','ignore':'one-sided'},
                                   'b':{'0':'crate','2':'can'},'c':{'4':'can'}})==dict(
        confirmed_ids=2,source_local_ids=5,participating_rovers=3)
    assert shared_identity_counts({'a':{'0':'crate'},'b':{}})==dict(
        confirmed_ids=0,source_local_ids=0,participating_rovers=0)
