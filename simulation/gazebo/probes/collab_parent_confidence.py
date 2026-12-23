"""Reliability of one measured part-parent observation; NOT P(same instance).

An ablation inspired by CrossMaps' confidence-weighted cell fusion. No model
call or learned calibration: choose weights before grading the replay. The
caller, not this score, checks independent viewpoints and hard contradictions.
"""
import math


def confidence_score(mutual_cover, peak_cover, silhouette, similarity=None):
    """Conservative support, in [0,1]; optional cosine can only reduce it.

    Cover values bound the weaker/stronger directed depth agreements; a
    one-sided projection isn't a substitute for support in both directions.
    Silhouette is the fraction/strength of the observed enclosing depth rim,
    normalized by the proposer. Missing appearance means geometry only.
    """
    def bounded(value):
        x = float(value)
        return max(0., min(1., x)) if math.isfinite(x) else 0.

    weak, strong = sorted((bounded(mutual_cover), bounded(peak_cover)))
    geometry = weak**0.50 * strong**0.25 * bounded(silhouette)**0.25
    if similarity is None:
        return geometry
    # Positive feature agreement is not an independent vote to join objects.
    # Absent a descriptor leave geometry alone; an invalid supplied one fails closed.
    return geometry * bounded(similarity)
