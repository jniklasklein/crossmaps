#!/bin/zsh
# No process-name or PID matching; asks only this checkout's owner to stop.
set -eu
cd -- "${0:A:h}"
exec /usr/bin/python3 ./sim_control.py
