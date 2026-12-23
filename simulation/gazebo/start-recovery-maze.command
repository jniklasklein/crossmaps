#!/bin/zsh
# Experimental maze and dashboard. The ordinary benchmark stays a control.
set -eu
cd -- "${0:A:h}"
exec ./start-benchmark.command --encounter-local-constraints --encounter-strict-retry --material-contradiction-veto --measured-part-recall "$@"
