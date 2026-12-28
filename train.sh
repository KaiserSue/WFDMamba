#!/usr/bin/env bash
set -euo pipefail

select_wt_entry() {
    case "$1" in
        ssm|rep) printf '%s\n' train.py ;;
        conv) printf '%s\n' train_wt_conv.py ;;
        *)
            printf 'WT_BRANCH must be ssm, conv, or rep, got %q\n' "$1" >&2
            return 2
            ;;
    esac
}

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
# if_spilt=true bash train.sh selects the channel-split RepConv model.
if_spilt="${if_spilt-false}"
if_use_decrease="${if_use_decrease-false}"
for name in if_spilt if_use_decrease; do
    case "${!name}" in
        true|false) ;;
        *)
            printf '%s must be true or false, got %q\n' "$name" "${!name}" >&2
            exit 2
            ;;
    esac
done

wt_branch="${WT_BRANCH-ssm}"
if [[ "$if_spilt" == true ]]; then
    wt_branch="${WT_BRANCH-rep}"
    if [[ "$wt_branch" != rep ]]; then
        printf 'if_spilt=true requires WT_BRANCH=rep, got %q\n' "$wt_branch" >&2
        exit 2
    fi
fi
entry=$(select_wt_entry "$wt_branch")
python_bin="${PYTHON_BIN:-python}"
process_count="${NPROC_PER_NODE:-1}"
config_path="${CFG_PATH:-configs/wfdmamba/wfdmamba_tiny.py}"

command=(env "WT_BRANCH=$wt_branch")
if [[ "$wt_branch" == rep ]]; then
    fft_modulation="${FFT_MODULATION-on}"
    case "$fft_modulation" in
        on|off) command+=("FFT_MODULATION=$fft_modulation" "if_spilt=$if_spilt" "if_use_decrease=$if_use_decrease") ;;
        *)
            printf 'FFT_MODULATION must be on or off, got %q\n' "$fft_modulation" >&2
            exit 2
            ;;
    esac
elif [[ -v FFT_MODULATION ]]; then
    printf 'FFT_MODULATION (on or off) requires WT_BRANCH=rep, got %q\n' "$wt_branch" >&2
    exit 2
fi

if [[ ! "$process_count" =~ ^[1-9][0-9]*$ ]]; then
    echo "NPROC_PER_NODE must be a positive integer" >&2
    exit 2
fi

dry_run=false
if [[ "${1:-}" == --dry-run ]]; then
    dry_run=true
    shift
fi

command+=("$python_bin")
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
