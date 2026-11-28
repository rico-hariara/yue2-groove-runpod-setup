#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# yue2_groove & SheetSage2 Unified Setup Script (RunPod Community / RTX 5000 Ada)
# ==============================================================================
# Designed for fresh RunPod Community sessions where system files and data are
# rebuilt on each run, targeting RTX 5000 Ada (Ada Lovelace) GPUs on a
# pytorch:2.2.0-cu1300-torch2121-ubuntu2404 container image.
#
# Usage:
#   chmod +x setup_yue2_sheetsage2.sh
#   ./setup_yue2_sheetsage2.sh              # Full fresh setup + verify + start UI
#   ./setup_yue2_sheetsage2.sh --no-ui      # Full fresh setup + verify only (no UI)
#   ./setup_yue2_sheetsage2.sh --restore    # Reinstall core .venv-sheetsage2 packages
#   ./setup_yue2_sheetsage2.sh --pin        # Save pinned packages to sheetsage2-pinned.txt
#
# Environment variables:
#   YUE2_TORCH_INDEX_URL -> Wheel index URL (default: https://download.pytorch.org/whl/cu124)
#   YUE2_TORCH_SPEC      -> PyTorch package spec (default: torch)
#   YUE2_TORCHVISION_VER -> Optional torchvision version pin (empty for auto-matching)
#   YUE2_REPO_URL        -> yue2_groove repository URL (optional)
#   YUE2_HOST            -> UI host (default: 0.0.0.0)
#   YUE2_PORT            -> UI port (default: 7860)
#   YUE2_TAB             -> Initial UI tab (default: 1)
# ==============================================================================

WORKSPACE_DIR="/workspace"
REPO_DIR="${WORKSPACE_DIR}/yue2_groove"
REPO_URL="${YUE2_REPO_URL:-}"
VENV_MAIN="${REPO_DIR}/.venv"
VENV_SHEETSAGE2="${REPO_DIR}/.venv-sheetsage2"
PY_SHEETSAGE2="${VENV_SHEETSAGE2}/bin/python"
PY_MAIN="${VENV_MAIN}/bin/python"
PIN_FILE="${REPO_DIR}/sheetsage2-pinned.txt"

# PyTorch & CUDA configuration tailored for RTX 5000 Ada on a
# pytorch:2.2.0-cu1300-torch2121-ubuntu2404 image; override via environment
# variables if specific wheel versions are needed.
TORCH_INDEX_URL="${YUE2_TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu124}"
TORCH_SPEC="${YUE2_TORCH_SPEC:-torch}"
TORCHVISION_VER="${YUE2_TORCHVISION_VER:-}"
TRANSFORMERS_VER="4.49.0"
TOKENIZERS_VER="0.21.4"
HF_HUB_VER="0.27.1"

HOST="${YUE2_HOST:-0.0.0.0}"
PORT="${YUE2_PORT:-7860}"
TAB="${YUE2_TAB:-1}"

log() {
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
}

ensure_uv() {
  if ! command -v uv >/dev/null 2>&1; then
    log "Installing uv package manager..."
    if command -v pip >/dev/null 2>&1; then
      pip install --no-cache-dir uv
    elif command -v python3 >/dev/null 2>&1 && python3 -m pip --version >/dev/null 2>&1; then
      python3 -m pip install --no-cache-dir uv
    else
      curl -LsSf https://astral.sh/uv/install.sh | sh
      export PATH="${HOME}/.local/bin:${PATH}"
    fi
  fi
}

prepare_workspace_dir() {
  mkdir -p "${WORKSPACE_DIR}"

  if [ -d "${REPO_DIR}" ] && [ "$(ls -A "${REPO_DIR}" 2>/dev/null)" ]; then
    log "Directory ${REPO_DIR} already exists and is non-empty."
    cd "${REPO_DIR}"
    return 0
  fi

  mkdir -p "${REPO_DIR}"
  if [ -n "${REPO_URL}" ]; then
    log "Cloning yue2_groove repository from ${REPO_URL}..."
    if GIT_TERMINAL_PROMPT=0 git clone "${REPO_URL}" "${REPO_DIR}"; then
      log "Repository cloned successfully into ${REPO_DIR}."
    else
      log "WARNING: Failed to clone ${REPO_URL}. Continuing with empty ${REPO_DIR}."
    fi
  else
    log "YUE2_REPO_URL is not set; using working directory ${REPO_DIR}."
  fi

  cd "${REPO_DIR}"
}

ensure_venvs() {
  ensure_uv
  cd "${REPO_DIR}"

  if [ ! -x "${PY_MAIN}" ]; then
    log "Creating main virtual environment at ${VENV_MAIN}..."
    uv venv --seed --python 3.12 "${VENV_MAIN}" || python3 -m venv "${VENV_MAIN}"
  fi

  if [ ! -x "${PY_SHEETSAGE2}" ]; then
    log "Creating SheetSage2 virtual environment at ${VENV_SHEETSAGE2}..."
    uv venv --seed --python 3.12 "${VENV_SHEETSAGE2}" || python3 -m venv "${VENV_SHEETSAGE2}"
  fi
}

install_torch_in_sheetsage2() {
  local force_flag="${1:-0}"
  local reinstall_args=()
  if [ "${force_flag}" -eq 1 ]; then
    reinstall_args+=(--force-reinstall --no-cache)
  fi

  if [ -n "${TORCHVISION_VER}" ]; then
    log "Installing ${TORCH_SPEC} and torchvision==${TORCHVISION_VER} from ${TORCH_INDEX_URL}..."
    uv pip install --no-config --python "${PY_SHEETSAGE2}" \
      "${reinstall_args[@]}" \
      --index-url "${TORCH_INDEX_URL}" \
      "${TORCH_SPEC}" \
      "torchvision==${TORCHVISION_VER}"
  else
    log "Installing ${TORCH_SPEC} and matching torchvision from ${TORCH_INDEX_URL}..."
    uv pip install --no-config --python "${PY_SHEETSAGE2}" \
      "${reinstall_args[@]}" \
      --index-url "${TORCH_INDEX_URL}" \
      "${TORCH_SPEC}" \
      torchvision
  fi
}

# Fresh install of SheetSage2 dependencies on every RunPod Community run so
# ephemeral container environments always get a clean, consistent build.
install_sheetsage2_deps() {
  ensure_uv
  if [ ! -x "${PY_SHEETSAGE2}" ]; then
    log "ERROR: ${PY_SHEETSAGE2} not found. Run full setup first."
    exit 1
  fi

  install_torch_in_sheetsage2 1

  log "Installing core runtime dependencies into ${VENV_SHEETSAGE2}..."
  uv pip install --no-config --python "${PY_SHEETSAGE2}" \
    --force-reinstall --no-cache \
    typing-extensions filelock fsspec sympy networkx jinja2 packaging numpy regex requests tqdm pyyaml safetensors

  log "Aligning transformers==${TRANSFORMERS_VER}, tokenizers==${TOKENIZERS_VER}, huggingface-hub==${HF_HUB_VER}..."
  uv pip install --no-config --python "${PY_SHEETSAGE2}" \
    --no-deps --force-reinstall \
    "transformers==${TRANSFORMERS_VER}" \
    "tokenizers==${TOKENIZERS_VER}" \
    "huggingface-hub==${HF_HUB_VER}"
}

# Install main application dependencies into .venv when repository files exist.
install_main_app_deps() {
  cd "${REPO_DIR}"

  if [ -f "pyproject.toml" ] || [ -f "setup.py" ]; then
    log "Installing yue2_groove package into ${VENV_MAIN}..."
    uv pip install --no-config --python "${PY_MAIN}" -e . --no-build-isolation || \
      uv pip install --no-config --python "${PY_MAIN}" -e .
  elif [ -f "requirements.txt" ]; then
    log "Installing main application requirements into ${VENV_MAIN}..."
    uv pip install --no-config --python "${PY_MAIN}" --force-reinstall --no-cache -r requirements.txt
  else
    log "No packaging or requirements file found in ${REPO_DIR}; skipping main app install."
  fi
}

pin_packages() {
  ensure_uv
  if [ ! -x "${PY_SHEETSAGE2}" ]; then
    log "ERROR: ${PY_SHEETSAGE2} not found."
    exit 1
  fi
  log "Saving pinned packages to ${PIN_FILE}..."
  uv pip freeze --no-config --python "${PY_SHEETSAGE2}" \
    | grep -E '^(torch|torchvision|transformers|tokenizers|huggingface-hub|mir-eval|pretty-midi)==' \
    > "${PIN_FILE}" || true
  cat "${PIN_FILE}"
}

# Verify installed package versions, CUDA availability, and detected GPU details.
verify_environment() {
  log "Verifying core package versions and GPU availability in ${VENV_SHEETSAGE2}..."
  "${PY_SHEETSAGE2}" -c "
import os, site, glob
nvidia_libs = [p for sp in site.getsitepackages() for p in glob.glob(os.path.join(sp, 'nvidia', '*', 'lib'))]
if nvidia_libs:
    os.environ['LD_LIBRARY_PATH'] = ':'.join(nvidia_libs + ([os.environ['LD_LIBRARY_PATH']] if os.environ.get('LD_LIBRARY_PATH') else []))
import torch, torchvision, transformers, tokenizers, huggingface_hub
print('torch:', torch.__version__, '| torchvision:', torchvision.__version__, '| transformers:', transformers.__version__, '| tokenizers:', tokenizers.__version__, '| huggingface-hub:', huggingface_hub.__version__)
print('cuda_available:', torch.cuda.is_available(), '| cuda_version:', torch.version.cuda)
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print('gpu_name:', torch.cuda.get_device_name(0), '| vram_gb:', round(props.total_memory / (1024**3), 2))
"
}

start_ui() {
  cd "${REPO_DIR}"

  if [ -x "${PY_MAIN}" ] && "${PY_MAIN}" -c "import yue2_groove" >/dev/null 2>&1; then
    log "Starting yue2_groove web UI on ${HOST}:${PORT} (tab ${TAB})..."
    exec "${PY_MAIN}" -m yue2_groove --host "${HOST}" --port "${PORT}" --tab "${TAB}"
  elif command -v python3 >/dev/null 2>&1 && python3 -c "import yue2_groove" >/dev/null 2>&1; then
    log "Starting yue2_groove web UI via system python3 on ${HOST}:${PORT} (tab ${TAB})..."
    exec python3 -m yue2_groove --host "${HOST}" --port "${PORT}" --tab "${TAB}"
  else
    log "WARNING: yue2_groove module is not available yet; skipping UI launch."
  fi
}

MODE="${1:-full}"

case "${MODE}" in
  --restore)
    install_sheetsage2_deps
    verify_environment
    log "SheetSage2 dependency restore complete."
    ;;
  --pin)
    pin_packages
    ;;
  --no-ui)
    prepare_workspace_dir
    ensure_venvs
    install_main_app_deps
    install_sheetsage2_deps
    pin_packages
    verify_environment
    log "Setup complete (--no-ui mode)."
    ;;
  full|"")
    prepare_workspace_dir
    ensure_venvs
    install_main_app_deps
    install_sheetsage2_deps
    pin_packages
    verify_environment
    start_ui
    ;;
  *)
    echo "Unknown option: ${MODE}"
    echo "Usage: $0 [--no-ui | --restore | --pin]"
    exit 1
    ;;
esac
