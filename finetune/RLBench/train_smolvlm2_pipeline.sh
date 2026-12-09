#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: train_smolvlm2_pipeline.sh ROBOPOINT_DIR RLBENCH_REPLAY_DIR RUN_DIR [-- RLBENCH_OPTIONS...]

ROBOPOINT_DIR contains detection_data.json and the extracted COCO images.
RLBENCH_REPLAY_DIR contains the prebuilt replay task directories.
RUN_DIR holds the heatmap checkpoint in pretrain/ and training logs in rlbench/.
Relative data and configuration paths are resolved from the repository root.

Environment options:
  RLBENCH_EXP_CONFIG=finetune/RLBench/configs/rlbench_smolvlm2_500m.yaml
  RLBENCH_MVT_CONFIG=path/to/optional-separate-mvt.yaml
  GPUS_PER_NODE=1 RLBENCH_PRETRAIN_BATCH_SIZE=4 RLBENCH_PRETRAIN_EPOCHS=8
  RLBENCH_PRETRAIN_RESUME=path/to/pretrain/checkpoint-N

An existing final heatmap checkpoint is reused unless RLBENCH_PRETRAIN_RESUME is set.
Pass RLBench options such as --epochs or --log_backend after --.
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
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/../.." && pwd)"
cd "$repo_root"
robopoint_dir="$(realpath -m -- "$1")"
replay_dir="$(realpath -m -- "$2")"
run_dir="$(realpath -m -- "$3")"
shift 3
if [[ $# -gt 0 ]]; then
    [[ $1 == -- ]] || fail 'Place RLBench options after --'
    shift
fi
for option in "$@"; do
    case ${option%%=*} in
        --exp_cfg_path|--mvt_cfg_path|--mvt_cfg_opts|--load_pretrain|--pretrain_path|--init_checkpoint|--init-checkpoint|--train_replay_storage_dir|--train-replay-storage-dir|--log_dir)
            fail "The pipeline sets the config, replay, initialization, and output paths. Remove ${option%%=*}."
            ;;
    esac
done

exp_config="$(realpath -m -- "${RLBENCH_EXP_CONFIG:-finetune/RLBench/configs/rlbench_smolvlm2_500m.yaml}")"
mvt_config="${RLBENCH_MVT_CONFIG:-}"
if [[ -n $mvt_config ]]; then
    mvt_config="$(realpath -m -- "$mvt_config")"
    [[ -f $mvt_config ]] || fail "Missing RLBench MVT config at $mvt_config"
fi
gpus="${GPUS_PER_NODE:-1}"
pretrain_dir="${run_dir}/pretrain"
resume="${RLBENCH_PRETRAIN_RESUME:-}"
if [[ -n $resume ]]; then
    resume="$(realpath -m -- "$resume")"
fi

[[ $gpus =~ ^[1-9][0-9]*$ ]] || fail 'GPUS_PER_NODE must be a positive integer'
[[ -f $exp_config ]] || fail "Missing RLBench experiment config at $exp_config"
[[ -d $replay_dir ]] && [[ -n $(find -L "$replay_dir" -mindepth 2 -maxdepth 2 -type f -name '*.replay' -print -quit) ]] ||
    fail "Missing prebuilt RLBench replay under $replay_dir"

# RLBench train_8x40.sh uses this directory. Share it with pretraining so that
# any paths in the model configuration resolve the same way in both stages.
cd "$script_dir"
export PYTHONPATH="${repo_root}:${repo_root}/finetune${PYTHONPATH:+:${PYTHONPATH}}"
mvt_config="$(python - "$exp_config" "$mvt_config" "${repo_root}/finetune/bridgevla/mvt/configs/rvt2_smolvlm2_500m.yaml" <<'PY'
import sys
from bridgevla.config import load_rlbench_configs

exp_path, mvt_path, legacy_mvt_path = sys.argv[1:]
_, _, source = load_rlbench_configs(exp_path, mvt_path or None, fallback_mvt_path=legacy_mvt_path)
if source != exp_path:
    print(source)
PY
)"
pretrain_mvt=()
rlbench_mvt=()
if [[ -n $mvt_config ]]; then
    pretrain_mvt=(--mvt-config "$mvt_config")
    rlbench_mvt=(--mvt_cfg_path "$mvt_config")
fi

if [[ -n $resume || ! -f $pretrain_dir/heatmap_pretrain.json || ! -f $pretrain_dir/model.safetensors ]]; then
    detection_json="${robopoint_dir}/detection_data.json"
    [[ -f $detection_json ]] || fail "Missing RoboPoint annotations at $detection_json"
    pretrain_options=(--rlbench --config "$exp_config" "${pretrain_mvt[@]}" --json-detection-path "$detection_json"
        --image-folder "$robopoint_dir" --output "$pretrain_dir"
        --batch-size "${RLBENCH_PRETRAIN_BATCH_SIZE:-4}" --epochs "${RLBENCH_PRETRAIN_EPOCHS:-8}")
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

printf 'Starting RLBench training with %s\n' "$pretrain_dir"
GPUS_PER_NODE="$gpus" exec bash "${script_dir}/train_8x40.sh" "$@" \
    --exp_cfg_path "$exp_config" "${rlbench_mvt[@]}" --train_replay_storage_dir "$replay_dir" \
    --load_pretrain --pretrain_path "$pretrain_dir" --log_dir "${run_dir}/rlbench"
