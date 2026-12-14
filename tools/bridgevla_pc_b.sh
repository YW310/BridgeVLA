#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)

fail() {
    printf '%s\n' "$*" >&2
    exit 1
}

configure_cuda_build() {
    export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
    [[ -x "$CUDA_HOME/bin/nvcc" ]] || fail "CUDA compiler missing at $CUDA_HOME/bin/nvcc."
    export PATH="$CUDA_HOME/bin:$PATH"
    export MAX_JOBS=${MAX_JOBS:-2}
    export TORCH_CUDA_ARCH_LIST
    TORCH_CUDA_ARCH_LIST=$(python -c '
import torch

capabilities = {torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())}
if not capabilities:
    raise SystemExit("No CUDA GPUs available to build extensions")
print(";".join(f"{major}.{minor}" for major, minor in sorted(capabilities)))
')
}

run_on_pc_b() {
    local env_prefix=$1 action=$2
    shift 2
    cd "$repo_root"
    if [[ -r .env.pc-b ]]; then
        source ./.env.pc-b
    fi

    local conda_hook=${BRIDGEVLA_CONDA_HOOK:-$HOME/miniconda3/etc/profile.d/conda.sh}
    [[ -x "$env_prefix/bin/python" ]] || fail "Missing Conda environment at $env_prefix. Run setup from PC_A."
    [[ -r "$conda_hook" ]] || fail "Missing Conda activation script at $conda_hook."
    set +u
    source "$conda_hook"
    conda activate "$env_prefix"
    set -u

    local libs="$repo_root/finetune/bridgevla/libs"
    export PYTHONPATH="$repo_root:$repo_root/finetune:$libs/point-renderer:$libs/YARR:$libs/peract_colab${PYTHONPATH:+:$PYTHONPATH}"
    if [[ -d "$repo_root/.bridgevla-remote/python/debugpy" ]]; then
        export PYTHONPATH="$PYTHONPATH:$repo_root/.bridgevla-remote/python"
    fi
    export PYTHONUNBUFFERED=1

    case "$action" in
        run)
            cd -- "$1"
            shift
            exec "$@"
            ;;
        debug)
            exec python -c '
import runpy
import sys
from pathlib import Path

import debugpy

debugpy.listen(("127.0.0.1", 5678))
print("BridgeVLA debug ready", flush=True)
debugpy.wait_for_client()
kind, target = sys.argv[1:3]
sys.argv = sys.argv[2:]
if kind == "module":
    runpy.run_module(target, run_name="__main__", alter_sys=True)
else:
    sys.path[0] = str(Path(target).parent)
    runpy.run_path(target, run_name="__main__")
' "$@"
            ;;
        debugger)
            exec python -c 'import debugpy'
            ;;
        env)
            printf 'PC_B host %s\n' "$(hostname)"
            python -c 'import sys, torch; print(sys.executable); print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, {torch.cuda.device_count()} GPUs")'
            nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.free --format=csv
            local name value
            for name in BRIDGEVLA_DATA_ROOT BRIDGEVLA_RAW_OHT BRIDGEVLA_OHT_REPLAY BRIDGEVLA_MODEL_ROOT BRIDGEVLA_SMOLVLM2 BRIDGEVLA_CHECKPOINT_ROOT HF_HUB_CACHE; do
                value=${!name-}
                if [[ -n "$value" ]]; then
                    printf '%s=%s\n' "$name" "$value"
                fi
            done
            ;;
        smoke)
            export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
            python -m finetune.OHT.train --help >/dev/null
            python -m finetune.OHT.vla_server --help >/dev/null
            exec python tools/bridgevla_gpu_smoke.py
            ;;
        renderer)
            configure_cuda_build
            exec python -m pip install --no-index --no-deps --no-build-isolation --force-reinstall --no-cache-dir "$libs/point-renderer"
            ;;
        pytorch3d)
            if python -c 'import torch; from pytorch3d import _C' 2>/dev/null; then
                return
            fi
            export MAX_JOBS=${MAX_JOBS:-4}
            configure_cuda_build
            export FORCE_CUDA=1
            local revision=75ebeeaea0908c5527e7b1e305fbc7681382db47
            local source="${BRIDGEVLA_PYTORCH3D_SOURCE:-pytorch3d @ https://codeload.github.com/facebookresearch/pytorch3d/tar.gz/$revision}"
            exec python -m pip install --no-index --no-deps --no-build-isolation --force-reinstall --no-cache-dir --timeout 15 --retries 1 "$source"
            ;;
        smolvlm2)
            if python -c 'import num2words' 2>/dev/null; then
                return
            fi
            exec python -m pip install --disable-pip-version-check --timeout 15 --retries 1 'num2words==0.5.14'
            ;;
        *)
            fail "Unknown remote command $action."
            ;;
    esac
}

if [[ ${1-} == _remote ]]; then
    shift
    run_on_pc_b "$@"
    exit
fi

remote_host=${BRIDGEVLA_REMOTE_HOST:-samsung@192.168.8.188}
remote_root=${BRIDGEVLA_REMOTE_PROJECT:-/mnt/sdc/yw.chen/project/BridgeVLA}
remote_env=${BRIDGEVLA_REMOTE_ENV:-/home/samsung/miniconda3/envs/bridgevla}
local_env=${BRIDGEVLA_LOCAL_ENV:-/home/yiwei/miniforge3/envs/bridgevla}
ssh_options=(-o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes -o UpdateHostKeys=no -o ServerAliveInterval=30)
printf -v rsync_shell '%q ' ssh "${ssh_options[@]}"
rsync_options=(-a --no-owner --no-group --safe-links --protect-args --mkpath -e "$rsync_shell")

ssh_command() {
    local command
    printf -v command '%q ' "$@"
    ssh "${ssh_options[@]}" "$remote_host" "$command"
}

remote_tool() {
    ssh_command bash "$remote_root/tools/bridgevla_pc_b.sh" _remote "$remote_env" "$@"
}

source_files() {
    local path
    git -C "$repo_root" ls-files -z --cached --others --exclude-standard |
        while IFS= read -r -d '' path; do
            case "$path" in
                .agents/*|.aws/*|.bridgevla-remote/*|.codex/*|.vscode/*|reports/*|exp/*|logs/*|outputs/*|results/*|data/*|dataset/*|datasets/*|checkpoints/*)
                    continue ;;
                .env|.env.*|*/.env|*/.env.*|*.key|*.pem|*.pt|*.pth|*.ckpt|*.safetensors|*.replay|*.so|*.cubin)
                    continue ;;
            esac
            if [[ -f "$repo_root/$path" || -L "$repo_root/$path" ]]; then
                printf '%s\0' "$path"
            fi
        done
}

sync_sources() {
    local timestamp
    timestamp=$(date -u +%Y%m%dT%H%M%S%N)
    source_files |
        rsync "${rsync_options[@]}" --omit-dir-times --from0 --files-from=- \
            --backup --backup-dir=".bridgevla-remote/backups/$timestamp" --info=stats1 \
            "$@" "$repo_root/" "$remote_host:$remote_root/"
}

start_debugger() {
    printf 'BridgeVLA debug starting\n'
    sync_sources
    if [[ -t 0 && -t 1 ]]; then ssh_options+=(-t); fi
    ssh_options+=(-o ExitOnForwardFailure=yes -L 127.0.0.1:5678:127.0.0.1:5678)
    remote_tool debug "$@"
}

install_environment() (
    local scratch archive remote_archive
    [[ -x "$local_env/bin/conda-pack" ]] || fail "conda-pack is missing from $local_env."
    scratch=$(mktemp -d)
    trap 'rm -rf -- "$scratch"' EXIT
    archive="$scratch/bridgevla.tar.gz"
    remote_archive="$remote_root/.bridgevla-remote/migration/${scratch##*/}.tar.gz"
    "$local_env/bin/conda-pack" --prefix "$local_env" --dest-prefix "$remote_env" \
        --exclude conda-meta/state --compress-level 1 --n-threads 4 --output "$archive"
    rsync "${rsync_options[@]}" --partial-dir=.rsync-partial --info=progress2 \
        "$archive" "$remote_host:$remote_archive"
    ssh_command bash -s -- "$remote_env" "$remote_archive" <<'INSTALL'
set -euo pipefail
prefix=$1 archive=$2
if [[ -e "$prefix" || -L "$prefix" ]]; then
    printf 'Already exists: %s\n' "$prefix" >&2
    exit 1
fi
parent=$(dirname -- "$prefix")
mkdir -p -- "$parent"
stage=$(mktemp -d "$parent/.bridgevla-install.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
tar -xzf "$archive" --no-same-owner -C "$stage"
test -x "$stage/bin/python"
mv -T --no-clobber -- "$stage" "$prefix"
test ! -d "$stage"
rm -- "$archive"
INSTALL
)

install_debugger() {
    local libraries
    if remote_tool debugger >/dev/null 2>&1; then
        return
    fi
    [[ -d "$HOME/.vscode/extensions" ]] || fail "Install the Python Debugger extension in VS Code on PC_A."
    libraries=$(find "$HOME/.vscode/extensions" -maxdepth 3 -type d \
        -path '*/ms-python.debugpy-*/bundled/libs' | sort -V | tail -n 1)
    [[ -n "$libraries" && -d "$libraries/debugpy" ]] || fail "The VS Code Python Debugger bundle is missing on PC_A."
    rsync "${rsync_options[@]}" --exclude __pycache__/ --exclude '*.pyc' \
        "$libraries/debugpy" "$remote_host:$remote_root/.bridgevla-remote/python/"
    remote_tool debugger
}

case "${1:-help}" in
    sync)
        shift
        case "${1-}" in
            --dry-run) sync_sources --dry-run --itemize-changes ;;
            "") sync_sources ;;
            *) fail "Usage: $0 sync [--dry-run]" ;;
        esac
        ;;
    setup)
        sync_sources
        status=0
        ssh_command test -x "$remote_env/bin/python" || status=$?
        case "$status" in
            0) ;;
            1) install_environment; remote_tool renderer ;;
            *) exit "$status" ;;
        esac
        remote_tool smolvlm2
        remote_tool pytorch3d
        install_debugger
        remote_tool env
        ;;
    env)
        remote_tool env
        ;;
    gpu)
        shift
        if (($# == 0)); then set -- -l 2; fi
        ssh_command nvidia-smi "$@"
        ;;
    run)
        shift
        (($# > 0)) || fail "Usage: $0 run COMMAND [ARG ...]"
        cwd=$(realpath --relative-to="$repo_root" -- "$PWD")
        [[ "$cwd" != .. && "$cwd" != ../* ]] || fail "Run this command from the local BridgeVLA workspace."
        sync_sources
        if [[ -t 0 && -t 1 ]]; then ssh_options+=(-t); fi
        remote_tool run "$cwd" "$@"
        ;;
    python|debug)
        action=$1
        shift
        (($# > 0)) || fail "Usage: $0 $action FILE.py [ARG ...]"
        file=$(realpath -e --relative-to="$repo_root" -- "$1")
        shift
        [[ "$file" == *.py && "$file" != ../* && -f "$repo_root/$file" ]] ||
            fail "Select a Python file inside the local BridgeVLA workspace."
        if ! source_files | grep -zFx -- "$file" >/dev/null; then
            fail "The selected file is excluded from source synchronization: $file"
        fi
        if [[ "$action" == debug ]]; then
            start_debugger file "$remote_root/$file" "$@"
        else
            sync_sources
            if [[ -t 0 && -t 1 ]]; then ssh_options+=(-t); fi
            remote_tool run . python "$remote_root/$file" "$@"
        fi
        ;;
    debug-module)
        shift
        (($# > 0)) || fail "Usage: $0 debug-module MODULE [ARG ...]"
        start_debugger module "$@"
        ;;
    smoke|renderer)
        sync_sources
        remote_tool "$1"
        ;;
    help|-h|--help)
        cat <<'USAGE'
Usage: bash tools/bridgevla_pc_b.sh COMMAND
  setup                  Sync and prepare the PC_B Conda environment and debugger
  sync [--dry-run]       Send source changes to PC_B with backups
  env                    Show the remote interpreter, GPU and asset paths
  gpu [ARG ...]          Monitor the remote GPUs or pass options to nvidia-smi
  run COMMAND [ARG ...]  Sync and execute in the corresponding PC_B directory
  python FILE [ARG ...]  Sync and run a local Python file on PC_B
  debug FILE [ARG ...]   Sync, run a file, and attach through an SSH tunnel
  debug-module MODULE [ARG ...]  Sync, run a Python module, and attach through SSH
  smoke                  Run the OHT entry points and CUDA renderer smoke test
  renderer               Rebuild the point renderer for the PC_B GPUs
USAGE
        ;;
    *)
        fail "Unknown command $1. Run with --help for usage."
        ;;
esac
