#!/usr/bin/env bash
set -euo pipefail

select_wt_entry() {
    case "$1" in
        ssm) printf '%s\n' train.py ;;
        conv) printf '%s\n' train_wt_conv.py ;;
        rep) printf '%s\n' train_rep_local.py ;;
        *)
            printf 'WT_BRANCH must be ssm, conv, or rep, got %q\n' "$1" >&2
            return 2
            ;;
    esac
}

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
entry=$(select_wt_entry "${WT_BRANCH-ssm}")
python_bin="${PYTHON_BIN:-python}"
process_count="${NPROC_PER_NODE:-1}"
config_path="${CFG_PATH:-configs/wfdmamba/wfdmamba_tiny.py}"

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
command+=("$entry" -c "$config_path" "$@")

if "$dry_run"; then
    printf '%q ' "${command[@]}"
    printf '\n'
    exit 0
fi
exec "${command[@]}"
