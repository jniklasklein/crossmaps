"""Synthetic camera ranges in metres; neither the real rover nor its drivers use these."""

# A colour camera sees surfaces even where the stereo pair cannot estimate
# metric distance. 50 m covers the maze diagonal (~21 m) and its approach views.
RGB_FAR_M = 50.0
# Preserve the simulated RGB-D profile's existing usable metric range. These
# are experiment settings, not a claim about a particular real OAK-D variant.
DEPTH_NEAR_M = 0.1
DEPTH_FAR_M = 8.0
