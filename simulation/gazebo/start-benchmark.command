#!/bin/zsh
# Finder baseline. Arguments after these defaults may override an experimental arm.
set -eu
cd -- "${0:A:h}"
exec ./start.command --benchmark --course maze --open-dashboard --maze-route parallel-view --perspective-checks --witness-search --scene-entity-replay --boundary-evaluation "$@"
