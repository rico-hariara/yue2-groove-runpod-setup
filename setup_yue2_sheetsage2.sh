#!/usr/bin/env bash
set -euo pipefail

# Prevent cross-filesystem hardlink warnings when uv cache is on container root
# and virtual environments reside on the /workspace volume disk.
export UV_LINK_MODE=copy

# ==============================================================================
# yue2_groove & SheetSage2 Unified Setup Script (RunPod Community)
# ==============================================================================
# Designed for RunPod Community sessions working inside the default /workspace
# volume disk across interchangeable NVIDIA GPUs (e.g., RTX 3090, RTX 4090,
# RTX 5000 Ada, RTX 5090, L40S, A100) on official RunPod PyTorch images with
# CUDA 12.8.1+ support.
#
# Execution order for full setup:
#   1. Check host/container CUDA & GPU availability early (fail-fast)
#   2. Prepare /workspace/yue2_groove & /workspace/YuE from source repos
#   3. Create .venv and .venv-sheetsage2 virtual environments (Python 3.12)
#   4. Install YuE, yue2_groove, and hf_transfer into .venv + align cu128 stack
#   5. Fresh install SheetSage2 deps (torch/torchvision/torchaudio, runtime,
#      hf_transfer, pretty_midi, mir_eval) + pin transformers/tokenizers/hf-hub
#   6. Save pinned packages, verify environment, install auto-start launcher,
#      and launch web UI (unless --no-ui)
#
# Usage:
#   chmod +x setup_yue2_sheetsage2.sh
#   ./setup_yue2_sheetsage2.sh              # Full setup + verify + autostart + UI
#   ./setup_yue2_sheetsage2.sh --no-ui      # Full setup + verify + autostart (no UI)
#   ./setup_yue2_sheetsage2.sh --restore    # Reinstall core .venv-sheetsage2 packages
#   ./setup_yue2_sheetsage2.sh --pin        # Save pinned packages to sheetsage2-pinned.txt
#
# Environment variables:
#   YUE2_REPO_URL                  -> yue2_groove repository URL
#                                     (default: https://github.com/deadjoe/yue2_groove.git)
#   YUE_REPO_URL                   -> YuE repository URL
#                                     (default: https://github.com/multimodal-art-projection/YuE.git)
#   YUE_DIR                        -> Target directory for YuE source (default: /workspace/YuE)
#   YUE2_TORCH_INDEX_URL           -> Wheel index URL (default: https://download.pytorch.org/whl/cu128)
#   YUE2_TORCH_SPEC                -> PyTorch package spec (default: torch)
#   YUE2_TORCHVISION_VER           -> Optional torchvision version pin (empty for auto-matching)
#   YUE2_TORCHAUDIO_VER            -> Optional torchaudio version pin (empty for auto-matching)
#   YUE2_GROOVE_SHEETSAGE_PYTHON   -> SheetSage2 venv Python binary
#                                     (default: /workspace/yue2_groove/.venv-sheetsage2/bin/python)
#   YUE2_HOST                      -> UI host (default: 0.0.0.0)
#   YUE2_PORT                      -> UI port (default: 7860)
#   YUE2_TAB                       -> Initial UI tab (default: 1)
# ==============================================================================

REPO_DIR="/workspace/yue2_groove"
REPO_URL="${YUE2_REPO_URL:-https://github.com/deadjoe/yue2_groove.git}"
YUE_DIR="${YUE_DIR:-/workspace/YuE}"
YUE_REPO_URL="${YUE_REPO_URL:-https://github.com/multimodal-art-projection/YuE.git}"
VENV_MAIN="${REPO_DIR}/.venv"
VENV_SHEETSAGE2="${REPO_DIR}/.venv-sheetsage2"
PY_SHEETSAGE2="${VENV_SHEETSAGE2}/bin/python"
PY_MAIN="${VENV_MAIN}/bin/python"
PIN_FILE="${REPO_DIR}/sheetsage2-pinned.txt"

export YUE2_GROOVE_SHEETSAGE_PYTHON="${YUE2_GROOVE_SHEETSAGE_PYTHON:-${PY_SHEETSAGE2}}"

# PyTorch & CUDA configuration aligned with CUDA 12.8+ (cu128) for broad
# compatibility across Ampere, Ada Lovelace, and Blackwell GPUs on RunPod.
TORCH_INDEX_URL="${YUE2_TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
TORCH_SPEC="${YUE2_TORCH_SPEC:-torch}"
TORCHVISION_VER="${YUE2_TORCHVISION_VER:-}"
TORCHAUDIO_VER="${YUE2_TORCHAUDIO_VER:-}"
TRANSFORMERS_VER="4.49.0"
TOKENIZERS_VER="0.21.4"
HF_HUB_VER="0.27.1"

HOST="${YUE2_HOST:-0.0.0.0}"
PORT="${YUE2_PORT:-7860}"
TAB="${YUE2_TAB:-1}"

log() {
  printf '[%s] %s\n' "$(date '+\%Y-\%m-\%d \%H:\%M:\%S')" "$*"
}

sync_git_repo() {
  local target_dir="$1"
  local repo_url="$2"
  local label="$3"

  mkdir -p "${target_dir}"

  if [ -z "${repo_url}" ]; then
    log "${label} URL is empty; using existing directory${target_dir}."
    return 0
  fi

  if [ -d "${target_dir}/.git" ]; then
    log "Existing git repository detected for ${label} in${target_dir}; fetching updates..."
    if GIT_TERMINAL_PROMPT=0 git -C "${target_dir}" fetch --all --prune && GIT_TERMINAL_PROMPT=0 git -C "${target_dir}" pull --ff-only; then
      log "Updated ${label} in${target_dir}."
    else
      log "WARNING: Could not fast-forward pull ${label} in${target_dir}; keeping current working tree."
    fi
    return 0
  fi

  if [ -z "$(ls -A "${target_dir}" 2>/dev/null)" ]; then
    log "Cloning ${label} from ${repo_url} into${target_dir}..."
    if GIT_TERMINAL_PROMPT=0 git clone "${repo_url}" "${target_dir}"; then
      log "Cloned ${label} into${target_dir}."
    else
      log "WARNING: Failed to clone ${label} from${repo_url}."
    fi
  else
    log "Initializing git repository in non-empty ${target_dir} for${label}..."
    GIT_TERMINAL_PROMPT=0 git -C "${target_dir}" init
    git -C "${target_dir}" remote add origin "${repo_url}" 2>/dev/null \vert{}\vert{} git -C "${target_dir}" remote set-url origin "${repo_url}"
    if GIT_TERMINAL_PROMPT=0 git -C "${target_dir}" fetch --all --prune; then
      if git -C "${target_dir}" show-ref --verify --quiet refs/remotes/origin/main; then
        git -C "${target_dir
