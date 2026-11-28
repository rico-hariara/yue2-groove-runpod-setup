script_v8 = """#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# yue2_groove & SheetSage2 Unified Setup Script (RunPod RTX 5090 / CUDA cu132)
# ==============================================================================
# Usage:
#   chmod +x setup_yue2_sheetsage2.sh
#   ./setup_yue2_sheetsage2.sh              # Full setup + verification + start UI
#   ./setup_yue2_sheetsage2.sh --no-ui      # Full setup + verification only (no UI)
#   ./setup_yue2_sheetsage2.sh --restore    # Restore core .venv-sheetsage2 packages only
#   ./setup_yue2_sheetsage2.sh --pin        # Save pinned packages to sheetsage2-pinned.txt
#
# Optional environment variables:
#   YUE2_REPO_URL   -> yue2_groove repo URL if available (leave empty if unavailable)
#   YUE2_TORCH_SPEC -> PyTorch package spec (default: torch)
#   YUE2_HOST       -> UI host (default: 0.0.0.0)
#   YUE2_PORT       -> UI port (default: 7860)
#   YUE2_TAB        -> Initial UI tab (default: 1)
# ==============================================================================

WORKSPACE_DIR="/workspace"
REPO_DIR="${WORKSPACE_DIR}/yue2_groove"
REPO_URL="${YUE2_REPO_URL:-}"
VENV_MAIN="${REPO_DIR}/.venv"
VENV_SHEETSAGE2="${REPO_DIR}/.venv-sheetsage2"
PY_SHEETSAGE2="${VENV_SHEETSAGE2}/bin/python"
PY_MAIN="${VENV_MAIN}/bin/python"
PIN_FILE="${REPO_DIR}/sheetsage2-pinned.txt"

TORCH_INDEX_URL="https://download.pytorch.org/whl/cu132"
TORCH_SPEC="${YUE2_TORCH_SPEC:-torch}"
TORCHVISION_VER="0.29.2+cu132"
TRANSFORMERS_VER="4.49.0"
TOKENIZERS_VER="0.21.4"
HF_HUB_VER="0.27.1"

HOST="${YUE2_HOST:-0.0.0.0}"
PORT="${YUE2_PORT:-7860}"
TAB="${YUE2_TAB:-1}"

log() {
  printf '[%s] %s\\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
}

ensure_uv() {
  if ! command -v uv >/dev/null 2>&1; then
    log "Installing uv..."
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

  if [ -d "${REPO_DIR}" ]; then
    log "Directory ${REPO_DIR} already exists."
    cd "${REPO_DIR}"
    return 0
  fi

  if [ -n "${REPO_URL}" ]; then
    log "Attempting to clone from ${REPO_URL}..."
    if GIT_TERMINAL_PROMPT=0 git clone "${REPO_URL}" "${REPO_DIR}"; then
      log "Cloned successfully into ${REPO_DIR}."
      cd "${REPO_DIR}"
      return 0
    else
      log "WARNING: Failed to clone ${REPO_URL}. Creating folder ${REPO_DIR}..."
      mkdir -p "${REPO_DIR}"
    fi
  else
    log "YUE2_REPO_URL is not set; creating working directory ${REPO_DIR}..."
    mkdir -p "${REPO_DIR}"
  fi

  cd "${REPO_DIR}"
}

ensure_venvs() {
  ensure_uv
  cd "${REPO_DIR}"

  if [ ! -d "${VENV_MAIN}" ]; then
    log "Creating main virtual environment at ${VENV_MAIN}..."
    uv venv --seed --python 3.12 "${VENV_MAIN}" || python3 -m venv "${VENV_MAIN}"
  fi

  if [ ! -d "${VENV_SHEETSAGE2}" ]; then
    log "Creating SheetSage2 virtual environment at ${VENV_SHEETSAGE2}..."
    uv venv --seed --python 3.12 "${VENV_SHEETSAGE2}" || python3 -m venv "${VENV_SHEETSAGE2}"
  fi
}

install_sheetsage2_deps() {
  ensure_uv
  if [ ! -x "${PY_SHEETSAGE2}" ]; then
    log "ERROR: ${PY_SHEETSAGE2} not found. Run without --restore first."
    exit 1
  fi

  log "Installing ${TORCH_SPEC} and torchvision==${TORCHVISION_VER} from cu132 index..."
  uv pip install --no-config --python "${PY_SHEETSAGE2}" \\
    --no-deps --force-reinstall \\
    --index-url "${TORCH_INDEX_URL}" \\
    "${TORCH_SPEC}" \\
    "torchvision==${TORCHVISION_VER}"

  log "Installing required runtime dependencies (typing-extensions, filelock, fsspec, sympy, networkx, jinja2, packaging, numpy, regex, requests, tqdm, pyyaml, safetensors)..."
  uv pip install --no-config --python "${PY_SHEETSAGE2}" \\
    typing-extensions filelock fsspec sympy networkx jinja2 packaging numpy regex requests tqdm pyyaml safetensors

  log "Aligning transformers==${TRANSFORMERS_VER}, tokenizers==${TOKENIZERS_VER}, huggingface-hub==${HF_HUB_VER}..."
  uv pip install --no-config --python "${PY_SHEETSAGE2}" \\
    --no-deps --force-reinstall \\
    "transformers==${TRANSFORMERS_VER}" \\
    "tokenizers==${TOKENIZERS_VER}" \\
    "huggingface-hub==${HF_HUB_VER}"
}

pin_packages() {
  ensure_uv
  if [ ! -x "${PY_SHEETSAGE2}" ]; then
    log "ERROR: ${PY_SHEETSAGE2} not found."
    exit 1
  fi
  log "Saving pinned packages to ${PIN_FILE}..."
  uv pip freeze --no-config --python "${PY_SHEETSAGE2}" \\
    | grep -E "^(torch|torchvision|transformers|tokenizers|huggingface-hub|mir-eval|pretty-midi)==" \\
    > "${PIN_FILE}" || true
  cat "${PIN_FILE}"
}

verify_environment() {
  log "Verifying core package versions in ${VENV_SHEETSAGE2}..."
  "${PY_SHEETSAGE2}" -c "import torch, torchvision, transformers, tokenizers, huggingface_hub; print('torch:', torch.__version__, '| torchvision:', torchvision.__version__, '| transformers:', transformers.__version__, '| tokenizers:', tokenizers.__version__, '| huggingface-hub:', huggingface_hub.__version__)"
}

start_ui() {
  cd "${REPO_DIR}"
  log "Starting yue2_groove web UI on ${HOST}:${PORT} (tab ${TAB})..."
  if [ -x "${PY_MAIN}" ]; then
    exec "${PY_MAIN}" -m yue2_groove --host "${HOST}" --port "${PORT}" --tab "${TAB}"
  else
    exec python3 -m yue2_groove --host "${HOST}" --port "${PORT}" --tab "${TAB}"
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
    install_sheetsage2_deps
    pin_packages
    verify_environment
    log "SheetSage2 setup complete (--no-ui mode)."
    ;;
  full|"")
    prepare_workspace_dir
    ensure_venvs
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
"""

with open("setup_yue2_sheetsage2.sh", "w", encoding="utf-8", newline="\n") as f:
    f.write(script_v8.lstrip())

import subprocess
res = subprocess.run(["bash", "-n", "setup_yue2_sheetsage2.sh"], capture_output=True, text=True)
print("bash -n exit code:", res.returncode, "stderr:", res.stderr)
