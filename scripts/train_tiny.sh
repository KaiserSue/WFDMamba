#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$project_root"

case "$#:${1-}" in
    0:)
        set --
        ;;
    1:--smoke)
        set -- --epochs 1 --train-batches 2 --val-batches 2 \
            --output-dir runs/wfdmamba/tiny_cifar100_smoke
        ;;
    *)
        echo "Usage: $0 [--smoke]" >&2
        exit 2
        ;;
esac

exec python train.py -c configs/wfdmamba/wfdmamba_tiny.py "$@"
