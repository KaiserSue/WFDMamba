#!/usr/bin/env bash
set -euo pipefail

# ==================== 训练参数（环境变量可覆盖默认值） ====================
# 示例：FFT_ALPHA=0.5 bash train.sh --dry-run
FFT_ALPHA="${FFT_ALPHA-0.2}"                  # FFT 步长调制强度，0 < alpha < 1
if_spilt="${if_spilt-false}"                  # true 开启通道拆分，自动选择 rep
if_use_decrease="${if_use_decrease-false}"    # rep 调制方向，false 为加，true 为减
WT_BRANCH="${WT_BRANCH-auto}"                 # auto / ssm / conv / rep，auto 默认 ssm
FFT_MODULATION="${FFT_MODULATION-auto}"       # rep 可选 on / off，auto 默认 on，off 时 alpha 无效

CFG_PATH="${CFG_PATH:-configs/wfdmamba/wfdmamba_tiny.py}"
PYTHON_BIN="${PYTHON_BIN:-python}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"         # 单机进程数
MASTER_PORT="${MASTER_PORT:-29500}"           # 多进程通信端口
# ==================== 参数检查与启动 ====================

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
for name in if_spilt if_use_decrease; do
    case "${!name}" in
        true|false) ;;
        *)
            printf '%s must be true or false, got %q\n' "$name" "${!name}" >&2
            exit 2
            ;;
    esac
done

if [[ "$WT_BRANCH" == auto ]]; then
    WT_BRANCH=ssm
    if [[ "$if_spilt" == true ]]; then
        WT_BRANCH=rep
    fi
fi
if [[ "$if_spilt" == true && "$WT_BRANCH" != rep ]]; then
    printf 'if_spilt=true requires WT_BRANCH=rep, got %q\n' "$WT_BRANCH" >&2
    exit 2
fi
case "$WT_BRANCH" in
    ssm|rep) entry=trainer/train.py ;;
    conv) entry=trainer/train_wt_conv.py ;;
    *)
        printf 'WT_BRANCH must be auto, ssm, conv, or rep, got %q\n' "$WT_BRANCH" >&2
        exit 2
        ;;
esac

command=(env "WT_BRANCH=$WT_BRANCH")
if [[ "$WT_BRANCH" == rep ]]; then
    if [[ "$FFT_MODULATION" == auto ]]; then
        FFT_MODULATION=on
    fi
    case "$FFT_MODULATION" in
        on|off) command+=("FFT_MODULATION=$FFT_MODULATION" "if_spilt=$if_spilt" "if_use_decrease=$if_use_decrease") ;;
        *)
            printf 'FFT_MODULATION must be auto, on or off, got %q\n' "$FFT_MODULATION" >&2
            exit 2
            ;;
    esac
elif [[ "$FFT_MODULATION" != auto ]]; then
    printf 'FFT_MODULATION (on or off) requires WT_BRANCH=rep, got %q\n' "$WT_BRANCH" >&2
    exit 2
else
    unset FFT_MODULATION
fi

if [[ ! "$NPROC_PER_NODE" =~ ^[1-9][0-9]*$ ]]; then
    echo "NPROC_PER_NODE must be a positive integer" >&2
    exit 2
fi

dry_run=false
if [[ "${1:-}" == --dry-run ]]; then
    dry_run=true
    shift
fi

command+=("$PYTHON_BIN")
if (( NPROC_PER_NODE > 1 )); then
    command+=(-m torch.distributed.run --nnodes=1 "--nproc_per_node=$NPROC_PER_NODE"
        "--master_port=$MASTER_PORT")
fi
command+=("$entry" -c "$CFG_PATH" --fft-alpha "$FFT_ALPHA" "$@")

if "$dry_run"; then
    printf '%q ' "${command[@]}"
    printf '\n'
    exit 0
fi
exec "${command[@]}"
