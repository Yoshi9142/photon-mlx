#!/bin/bash

set -e
cd "$(dirname "$0")"

export PHOTON_PRECISION="${1:-4}"

echo "PHOTON-MLX v$(cat VERSION)"
echo "Precision: $PHOTON_PRECISION"

exec python -m uvicorn photon_server:app \
    --host 127.0.0.1 \
    --port "${2:-8088}"
