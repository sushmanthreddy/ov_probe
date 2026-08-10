#!/usr/bin/env bash
# Source this file from a Bash session; executing it cannot update the caller.

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    printf 'source scripts/session_env.sh instead of executing it\n' >&2
    exit 2
fi

_ov_probe_data_root="/home/jovyan/susmered-datavol-1/attention-head-program-synthesis"
_ov_probe_credentials="/home/jovyan/.config/llm/env"
_ov_probe_session_dir="${PWD}"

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

# The shared bashrc changes directory. Preserve the caller's worktree.
if ! cd "${_ov_probe_session_dir}"; then
    printf 'failed to restore session directory: %s\n' "${_ov_probe_session_dir}" >&2
    return 1
fi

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
export OV_PROBE_ARTIFACTS="${_ov_probe_data_root}/artifacts/ov"

# The shared shell sets PIP_USER=true.  That redirects venv installs into the
# shared ~/.local site and would couple QK and OV dependencies, so override it.
export PIP_USER=false
export PYTHONNOUSERSITE=1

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
    "${NUMBA_CACHE_DIR}" \
    "${OV_PROBE_ARTIFACTS}"; then
    printf 'failed to create one or more cache directories under %s\n' "${_ov_probe_data_root}" >&2
    return 1
fi

printf 'OPENAI_API_KEY: %s\n' "${OPENAI_API_KEY:+set}"
printf 'ANTHROPIC_API_KEY: %s\n' "${ANTHROPIC_API_KEY:+set}"
printf 'AWS_ACCESS_KEY_ID: %s\n' "${AWS_ACCESS_KEY_ID:+set}"
printf 'AWS_SECRET_ACCESS_KEY: %s\n' "${AWS_SECRET_ACCESS_KEY:+set}"

unset _ov_probe_credentials _ov_probe_data_root _ov_probe_session_dir
