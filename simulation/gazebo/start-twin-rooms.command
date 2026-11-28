#!/bin/zsh
# Explicit opt-in to the original aliasing stress test, with its historical defaults.
set -eu
cd -- "${0:A:h}"
exec ./start.command --benchmark --course twin-rooms --open-dashboard "$@"
