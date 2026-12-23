"""Experimental pre-confirmation decision. Never promote a fit or change its pose."""


def status(evidence):
    """Distinguish a contradiction from an unobservable test.

    Three testable patches are necessary (not sufficient) for a direct
    triangle. With fewer, wait unless a local landmark edge was matched
    in the direct pair or one of its already available neighbors.
    """
    if evidence['veto']:
        return 'contradicted'
    if evidence['pair_tested'] < 3 and not evidence['supported']:
        return 'wait'
    return 'eligible'
