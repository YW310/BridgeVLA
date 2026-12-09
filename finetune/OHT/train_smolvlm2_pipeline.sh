#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: train_smolvlm2_pipeline.sh ROBOPOINT_DIR REPLAY_DIR RUN_DIR [-- OHT_OPTIONS...]

ROBOPOINT_DIR contains detection_data.json and the extracted images.
REPLAY_DIR points to a completed V4 replay.
RUN_DIR holds the heatmap checkpoint in pretrain/ and OHT runs in oht/.
Relative paths are resolved from the repository root.

Environment options:
  OHT_CONFIG=finetune/OHT/configs/oht_chunk_v4_smolvlm2_500m.yaml
  GPUS_PER_NODE=1 OHT_PRETRAIN_BATCH_SIZE=4 OHT_PRETRAIN_EPOCHS=8
  OHT_PRETRAIN_RESUME=path/to/pretrain/checkpoint-N

An existing final heatmap checkpoint is reused unless OHT_PRETRAIN_RESUME is set.
Pass fine-tuning options such as --epochs or --log-backend after --.
EOF
}

fail() {
    printf '%s\n' "$1" >&2
    exit 2
}

case ${1:-} in -h|--help) usage; exit 0 ;; esac
if [[ $# -lt 3 || -z $1 || -z $2 || -z $3 ]]; then
    usage >&2
    exit 2
fi
robopoint_dir=$1
replay_dir=$2
run_dir=$3
shift 3
if [[ $# -gt 0 ]]; then
    [[ $1 == -- ]] || fail 'Place OHT options after --'
    shift
fi
for option in "$@"; do
    case ${option%%=*} in
        --config|--replay|--pretrain-path|--init-checkpoint|--output|--log-dir|--log_dir)
            fail "The pipeline sets the config, replay, initialization, and output paths. Remove ${option%%=*}."
            ;;
    esac
done

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${script_dir}/../.."
config="${OHT_CONFIG:-finetune/OHT/configs/oht_chunk_v4_smolvlm2_500m.yaml}"
gpus="${GPUS_PER_NODE:-1}"
pretrain_dir="${run_dir}/pretrain"
resume="${OHT_PRETRAIN_RESUME:-}"

[[ $gpus =~ ^[1-9][0-9]*$ ]] || fail 'GPUS_PER_NODE must be a positive integer'
[[ -f $config ]] || fail "Missing OHT config at $config"
[[ -f $replay_dir/contract.json && -f $replay_dir/complete.json ]] || fail "Missing completed V4 replay at $replay_dir"

if [[ -n $resume || ! -f $pretrain_dir/heatmap_pretrain.json || ! -f $pretrain_dir/model.safetensors ]]; then
    detection_json="${robopoint_dir}/detection_data.json"
    [[ -f $detection_json ]] || fail "Missing RoboPoint annotations at $detection_json"
    pretrain_options=(--config "$config" --json-detection-path "$detection_json"
        --image-folder "$robopoint_dir" --output "$pretrain_dir"
        --batch-size "${OHT_PRETRAIN_BATCH_SIZE:-4}" --epochs "${OHT_PRETRAIN_EPOCHS:-8}")
    if [[ -n $resume ]]; then
        pretrain_options+=(--resume "$resume")
    fi
    printf 'Starting RoboPoint heatmap pretraining in %s\n' "$pretrain_dir"
    torchrun --standalone --nnodes=1 --nproc-per-node="$gpus" \
        -m pretrain.pretrain_smolvlm2 "${pretrain_options[@]}"
    [[ -f $pretrain_dir/heatmap_pretrain.json && -f $pretrain_dir/model.safetensors ]] ||
        fail "Missing final heatmap checkpoint at $pretrain_dir"
else
    printf 'Reusing heatmap checkpoint in %s\n' "$pretrain_dir"
fi

printf 'Starting V4 OHT training with %s\n' "$pretrain_dir"
GPUS_PER_NODE="$gpus" exec bash "${script_dir}/train_8x40.sh" "$@" \
    --config "$config" --replay "$replay_dir" --pretrain-path "$pretrain_dir" --log-dir "${run_dir}/oht"
