#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 6 ]]; then
    echo "Usage: $0 BAG.db3 CALIBRATION_DIR FRONTEND REFERENCE_CONFIG OUTPUT DURATION_S" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
python=${PYTHON:-python3}
mkdir "$5"
"$python" "$here/prepare.py" "$1" "$2" "$5/cache" --frontend "$3" --duration "$6"
for mode in geometry semantic; do
    "$python" "$here/../dataset_e2e.py" --manifest "$5/cache/manifest.json" --mode "$mode" \
        --output "$5/$mode" --duration-s "$6" --max-frames 10000 --allow-auto-alignment
    "$python" "$here/score.py" "$5/$mode" "$4"
done
