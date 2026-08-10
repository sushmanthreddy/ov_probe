#!/usr/bin/env bash
# Source this file from a Bash session; executing it cannot update the caller.

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    printf 'source scripts/session_env.sh instead of executing it\n' >&2
    exit 2
fi

_ov_probe_data_root="/home/jovyan/susmered-datavol-1/attention-head-program-synthesis"
_ov_probe_credentials="/home/jovyan/.config/llm/env"

if [[ ! -r "${_ov_probe_credentials}" ]]; then
    printf 'credential file is missing or unreadable: %s\n' "${_ov_probe_credentials}" >&2
    return 1
fi

if [[ ! -d "${_ov_probe_data_root}" || ! -w "${_ov_probe_data_root}" ]]; then
    printf 'data root is missing or not writable: %s\n' "${_ov_probe_data_root}" >&2
    return 1
fi

# The credential file is private. Suppress all output while loading it.
if ! source "${_ov_probe_credentials}" >/dev/null 2>&1; then
    printf 'failed to load the private credential file\n' >&2
    return 1
fi
source /home/jovyan/.bashrc >/dev/null 2>&1 || true

export PATH="/home/jovyan/.local/bin:/home/jovyan/.npm-global/bin:${PATH}"
export OV_PROBE_DATA_ROOT="${_ov_probe_data_root}"
export HF_HOME="${_ov_probe_data_root}/cache/huggingface"
export HF_HUB_CACHE="${HF_HOME}/hub"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export HF_ASSETS_CACHE="${HF_HOME}/assets"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
export TORCH_HOME="${_ov_probe_data_root}/cache/torch"
export PYTORCH_KERNEL_CACHE_PATH="${TORCH_HOME}/kernels"
export PIP_CACHE_DIR="${_ov_probe_data_root}/cache/pip"
export UV_CACHE_DIR="${_ov_probe_data_root}/cache/uv"
export XDG_CACHE_HOME="${_ov_probe_data_root}/cache/xdg"
export TRITON_CACHE_DIR="${_ov_probe_data_root}/cache/triton"
export NUMBA_CACHE_DIR="${_ov_probe_data_root}/cache/numba"

if ! mkdir -p -- \
    "${HF_HUB_CACHE}" \
    "${HF_DATASETS_CACHE}" \
    "${HF_ASSETS_CACHE}" \
    "${TRANSFORMERS_CACHE}" \
    "${TORCH_HOME}" \
    "${PYTORCH_KERNEL_CACHE_PATH}" \
    "${PIP_CACHE_DIR}" \
    "${UV_CACHE_DIR}" \
    "${XDG_CACHE_HOME}" \
    "${TRITON_CACHE_DIR}" \
    "${NUMBA_CACHE_DIR}"; then
    printf 'failed to create one or more cache directories under %s\n' "${_ov_probe_data_root}" >&2
    return 1
fi

unset _ov_probe_credentials _ov_probe_data_root
