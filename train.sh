#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python_bin="${PYTHON_BIN:-python}"
process_count="${NPROC_PER_NODE:-1}"
config_path="${CFG_PATH:-configs/wfdmamba/wfdmamba_tiny_fmobile.py}"

if [[ ! "$process_count" =~ ^[1-9][0-9]*$ ]]; then
    echo "NPROC_PER_NODE must be a positive integer" >&2
    exit 2
fi

dry_run=false
if [[ "${1:-}" == --dry-run ]]; then
    dry_run=true
    shift
fi

command=("$python_bin")
if (( process_count > 1 )); then
    command+=(-m torch.distributed.run --nnodes=1 "--nproc_per_node=$process_count"
        "--master_port=${MASTER_PORT:-29500}")
fi
command+=(train_fmobile.py -c "$config_path" "$@")

if "$dry_run"; then
    printf '%q ' "${command[@]}"
    printf '\n'
    exit 0
fi
exec "${command[@]}"
