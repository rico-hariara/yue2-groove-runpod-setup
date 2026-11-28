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
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
}

sync_git_repo() {
  local target_dir="$1"
  local repo_url="$2"
  local label="$3"

  mkdir -p "${target_dir}"

  if [ -z "${repo_url}" ]; then
    log "${label} URL is empty; using existing directory ${target_dir}."
    return 0
  fi

  if [ -d "${target_dir}/.git" ]; then
    log "Existing git repository detected for ${label} in ${target_dir}; fetching updates..."
    if GIT_TERMINAL_PROMPT=0 git -C "${target_dir}" fetch --all --prune && GIT_TERMINAL_PROMPT=0 git -C "${target_dir}" pull --ff-only; then
      log "Updated ${label} in ${target_dir}."
    else
      log "WARNING: Could not fast-forward pull ${label} in ${target_dir}; keeping current working tree."
    fi
    return 0
  fi

  if [ -z "$(ls -A "${target_dir}" 2>/dev/null)" ]; then
    log "Cloning ${label} from ${repo_url} into ${target_dir}..."
    if GIT_TERMINAL_PROMPT=0 git clone "${repo_url}" "${target_dir}"; then
      log "Cloned ${label} into ${target_dir}."
    else
      log "WARNING: Failed to clone ${label} from ${repo_url}."
    fi
  else
    log "Initializing git repository in non-empty ${target_dir} for ${label}..."
    GIT_TERMINAL_PROMPT=0 git -C "${target_dir}" init
    git -C "${target_dir}" remote add origin "${repo_url}" 2>/dev/null || git -C "${target_dir}" remote set-url origin "${repo_url}"
    if GIT_TERMINAL_PROMPT=0 git -C "${target_dir}" fetch --all --prune; then
      if git -C "${target_dir}" show-ref --verify --quiet refs/remotes/origin/main; then
        git -C "${target_dir}" checkout -B main origin/main
      elif git -C "${target_dir}" show-ref --verify --quiet refs/remotes/origin/master; then
        git -C "${target_dir}" checkout -B master origin/master
      fi
      log "Checked out ${label} source into ${target_dir}."
    else
      log "WARNING: Failed to fetch ${label} from ${repo_url}."
    fi
  fi
}

# Step 1: Fail fast if nvidia-smi is missing or PyTorch cannot initialize CUDA.
check_cuda_compatibility() {
  log "Checking CUDA driver and GPU availability before setup..."

  if ! command -v nvidia-smi >/dev/null 2>&1; then
    log "ERROR: nvidia-smi not found. Cannot verify NVIDIA GPU driver."
    exit 1
  fi

  nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader || {
    log "ERROR: nvidia-smi failed to query GPU state."
    exit 1
  }

  if command -v python3 >/dev/null 2>&1 && python3 -c "import torch" >/dev/null 2>&1; then
    python3 -c "
import sys, torch
cuda_ok = torch.cuda.is_available()
print('preflight_torch:', torch.__version__, '| cuda_available:', cuda_ok, '| cuda_version:', torch.version.cuda)
if not cuda_ok:
    print('ERROR: CUDA is not available in Python runtime (check NVIDIA_VISIBLE_DEVICES or RunPod node).', file=sys.stderr)
    sys.exit(1)
print('preflight_gpu:', torch.cuda.get_device_name(0))
"
  else
    log "System python3 has no preinstalled torch; proceeding with nvidia-smi check and venv setup."
  fi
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

# Step 2: Prepare /workspace/yue2_groove and /workspace/YuE before venv creation.
prepare_workspace_dir() {
  sync_git_repo "${REPO_DIR}" "${REPO_URL}" "yue2_groove"
  sync_git_repo "${YUE_DIR}" "${YUE_REPO_URL}" "YuE"
  cd "${REPO_DIR}"
}

# Step 3: Create isolated Python 3.12 virtual environments inside /workspace/yue2_groove.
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

install_torch_into_venv() {
  local target_python="$1"
  local force_flag="${2:-0}"
  local reinstall_args=()
  local vision_pkg="torchvision"
  local audio_pkg="torchaudio"

  if [ "${force_flag}" -eq 1 ]; then
    reinstall_args+=(--force-reinstall --no-cache)
  fi

  if [ -n "${TORCHVISION_VER}" ]; then
    vision_pkg="torchvision==${TORCHVISION_VER}"
  fi

  if [ -n "${TORCHAUDIO_VER}" ]; then
    audio_pkg="torchaudio==${TORCHAUDIO_VER}"
  fi

  log "Installing ${TORCH_SPEC}, ${vision_pkg}, and ${audio_pkg} from ${TORCH_INDEX_URL} into ${target_python}..."
  uv pip install --no-config --python "${target_python}" \
    "${reinstall_args[@]}" \
    --index-url "${TORCH_INDEX_URL}" \
    "${TORCH_SPEC}" \
    "${vision_pkg}" \
    "${audio_pkg}"
}

# Step 4a: Install YuE, yue2_groove, and hf_transfer into .venv, then align
# PyTorch/torchvision/torchaudio in .venv to TORCH_INDEX_URL.
install_main_app_deps() {
  cd "${REPO_DIR}"

  if [ -f "${YUE_DIR}/pyproject.toml" ] || [ -f "${YUE_DIR}/setup.py" ]; then
    log "Installing YuE package from ${YUE_DIR} into ${VENV_MAIN}..."
    uv pip install --no-config --python "${PY_MAIN}" "${YUE_DIR}" --no-build-isolation || \
      uv pip install --no-config --python "${PY_MAIN}" "${YUE_DIR}" || \
      log "WARNING: Could not install YuE package automatically; check ${YUE_DIR} requirements if needed."
  elif [ -f "${YUE_DIR}/requirements.txt" ]; then
    log "Installing YuE requirements from ${YUE_DIR}/requirements.txt into ${VENV_MAIN}..."
    uv pip install --no-config --python "${PY_MAIN}" -r "${YUE_DIR}/requirements.txt" || \
      log "WARNING: Some YuE requirements failed to install; inspect ${YUE_DIR}/requirements.txt."
  fi

  if [ -f "pyproject.toml" ] || [ -f "setup.py" ]; then
    log "Found packaging manifest in ${REPO_DIR}; installing yue2_groove into ${VENV_MAIN}..."
    uv pip install --no-config --python "${PY_MAIN}" -e . --no-build-isolation || \
      uv pip install --no-config --python "${PY_MAIN}" -e .
  elif [ -f "requirements.txt" ]; then
    log "Found requirements.txt in ${REPO_DIR}; installing dependencies into ${VENV_MAIN}..."
    uv pip install --no-config --python "${PY_MAIN}" --force-reinstall --no-cache -r requirements.txt
  else
    log "No packaging or requirements file found in ${REPO_DIR}; inspect repository files before main app install."
  fi

  log "Installing hf_transfer into ${VENV_MAIN} for fast Hugging Face downloads..."
  uv pip install --no-config --python "${PY_MAIN}" hf_transfer || \
    log "WARNING: Failed to install hf_transfer; falling back to standard huggingface_hub transfer."

  install_torch_into_venv "${PY_MAIN}" 1
}

# Step 4b: Fresh install of SheetSage2 dependencies on every RunPod Community run
# so ephemeral container environments always get a clean, consistent build.
install_sheetsage2_deps() {
  ensure_uv
  if [ ! -x "${PY_SHEETSAGE2}" ]; then
    log "ERROR: ${PY_SHEETSAGE2} not found. Run full setup first."
    exit 1
  fi

  install_torch_into_venv "${PY_SHEETSAGE2}" 1

  log "Installing core runtime dependencies into ${VENV_SHEETSAGE2}..."
  uv pip install --no-config --python "${PY_SHEETSAGE2}" \
    --force-reinstall --no-cache \
    typing-extensions filelock fsspec sympy networkx jinja2 packaging numpy regex requests tqdm pyyaml safetensors

  log "Installing SheetSage2 runtime helpers (hf_transfer, pretty_midi, mir_eval) into ${VENV_SHEETSAGE2}..."
  uv pip install --no-config --python "${PY_SHEETSAGE2}" hf_transfer pretty_midi mir_eval

  log "Aligning transformers==${TRANSFORMERS_VER}, tokenizers==${TOKENIZERS_VER}, huggingface-hub==${HF_HUB_VER}..."
  uv pip install --no-config --python "${PY_SHEETSAGE2}" \
    --no-deps --force-reinstall \
    "transformers==${TRANSFORMERS_VER}" \
    "tokenizers==${TOKENIZERS_VER}" \
    "huggingface-hub==${HF_HUB_VER}"
}

pin_packages() {
  ensure_uv
  if [ ! -x "${PY_SHEETSAGE2}" ]; then
    log "ERROR: ${PY_SHEETSAGE2} not found."
    exit 1
  fi
  log "Saving pinned packages to ${PIN_FILE}..."
  uv pip freeze --no-config --python "${PY_SHEETSAGE2}" \
    | grep -E '^(torch|torchvision|torchaudio|transformers|tokenizers|huggingface-hub|mir-eval|pretty-midi)==' \
    > "${PIN_FILE}" || true
  cat "${PIN_FILE}"
}

# Step 6a: Verify installed package versions, CUDA availability, and GPU details.
# Fails fast if CUDA is unavailable so broken RunPod nodes are caught immediately.
verify_environment() {
  log "Verifying core package versions and GPU availability in ${VENV_SHEETSAGE2}..."
  "${PY_SHEETSAGE2}" -c "
import os, sys, site, glob
nvidia_libs = [p for sp in site.getsitepackages() for p in glob.glob(os.path.join(sp, 'nvidia', '*', 'lib'))]
if nvidia_libs:
    os.environ['LD_LIBRARY_PATH'] = ':'.join(nvidia_libs + ([os.environ['LD_LIBRARY_PATH']] if os.environ.get('LD_LIBRARY_PATH') else []))
import torch, torchvision, torchaudio, transformers, tokenizers, huggingface_hub, pretty_midi, mir_eval
has_hf_transfer = False
try:
    import hf_transfer  # noqa: F401
    has_hf_transfer = True
except ImportError:
    pass
print('torch:', torch.__version__, '| torchvision:', torchvision.__version__, '| torchaudio:', torchaudio.__version__, '| transformers:', transformers.__version__, '| tokenizers:', tokenizers.__version__, '| huggingface-hub:', huggingface_hub.__version__, '| hf_transfer:', has_hf_transfer, '| pretty_midi:', pretty_midi.__version__, '| mir_eval:', mir_eval.__version__)
cuda_ok = torch.cuda.is_available()
print('cuda_available:', cuda_ok, '| cuda_version:', torch.version.cuda)
if not cuda_ok:
    print('ERROR: CUDA is not available inside this container (check NVIDIA_VISIBLE_DEVICES or RunPod host driver).', file=sys.stderr)
    sys.exit(1)
props = torch.cuda.get_device_properties(0)
print('gpu_name:', torch.cuda.get_device_name(0), '| vram_gb:', round(props.total_memory / (1024**3), 2))
"

  if [ -x "${PY_MAIN}" ]; then
    log "Checking CUDA availability and hf_transfer inside main app environment ${VENV_MAIN}..."
    "${PY_MAIN}" -c "
import torch, torchaudio
has_hf_transfer = False
try:
    import hf_transfer  # noqa: F401
    has_hf_transfer = True
except ImportError:
    pass
print('main_venv_torch:', torch.__version__, '| torchaudio:', torchaudio.__version__, '| cuda_available:', torch.cuda.is_available(), '| cuda_version:', torch.version.cuda, '| hf_transfer:', has_hf_transfer)
" || true
  fi
}

# Step 6b: Install persistent auto-start launcher in /workspace so pod restarts
# bring the web UI back automatically without manual terminal commands.
install_autostart() {
  local launcher_path="/workspace/start_yue2_groove.sh"
  local log_path="/workspace/yue2_groove_ui.log"
  local startup_marker="# >>> YUE2_GROOVE_AUTOSTART >>>"
  local startup_end="# <<< YUE2_GROOVE_AUTOSTART <<<"

  log "Configuring persistent auto-start launcher at ${launcher_path}..."

  cat > "${launcher_path}" <<EOF
#!/usr/bin/env bash
set -euo pipefail

export UV_LINK_MODE=copy
export YUE2_GROOVE_SHEETSAGE_PYTHON="${PY_SHEETSAGE2}"

LOG_FILE="${log_path}"
HOST_VAL="${HOST}"
PORT_VAL="${PORT}"
TAB_VAL="${TAB}"
APP_DIR="${REPO_DIR}"
PY_BIN="${PY_MAIN}"

# Wait briefly for GPU/CUDA readiness after pod restart
for _ in \$(seq 1 30); do
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    break
  fi
  sleep 2
done

# Avoid starting a duplicate UI instance if port is already listening
if ss -tln 2>/dev/null | grep -q ":\${PORT_VAL}\b" || netstat -tln 2>/dev/null | grep -q ":\${PORT_VAL}\b"; then
  echo "[\$(date '+%Y-%m-%d %H:%M:%S')] Port \${PORT_VAL} already in use; skipping duplicate launch." >> "\${LOG_FILE}"
  exit 0
fi

cd "\${APP_DIR}"
echo "[\$(date '+%Y-%m-%d %H:%M:%S')] Auto-starting yue2_groove UI on \${HOST_VAL}:\${PORT_VAL} (tab \${TAB_VAL})..." >> "\${LOG_FILE}"

if [ -x "\${PY_BIN}" ] && "\${PY_BIN}" -c "import yue2_groove" >/dev/null 2>&1; then
  exec "\${PY_BIN}" -m yue2_groove --host "\${HOST_VAL}" --port "\${PORT_VAL}" --tab "\${TAB_VAL}" >> "\${LOG_FILE}" 2>&1
elif command -v python3 >/dev/null 2>&1 && python3 -c "import yue2_groove" >/dev/null 2>&1; then
  exec python3 -m yue2_groove --host "\${HOST_VAL}" --port "\${PORT_VAL}" --tab "\${TAB_VAL}" >> "\${LOG_FILE}" 2>&1
else
  echo "[\$(date '+%Y-%m-%d %H:%M:%S')] ERROR: yue2_groove module not found." >> "\${LOG_FILE}"
  exit 1
fi
EOF

  chmod +x "${launcher_path}"

  local hook_snippet
  hook_snippet=$(cat <<EOF
${startup_marker}
if [ -x "${launcher_path}" ]; then
  nohup "${launcher_path}" >/dev/null 2>&1 < /dev/null &
fi
${startup_end}
EOF
)

  if [ -f /root/.bashrc ]; then
    sed -i "/${startup_marker}/,/${startup_end}/d" /root/.bashrc
    printf '\n%s\n' "${hook_snippet}" >> /root/.bashrc
  fi

  if [ -f /etc/rc.local ]; then
    sed -i "/${startup_marker}/,/${startup_end}/d" /etc/rc.local
    chmod +x /etc/rc.local || true
    printf '\n%s\n' "${hook_snippet}" >> /etc/rc.local
  fi

  log "Auto-start launcher installed. UI logs will be written to ${log_path}."
}

# Step 6c: Launch yue2_groove UI if available.
start_ui() {
  cd "${REPO_DIR}"
  export YUE2_GROOVE_SHEETSAGE_PYTHON="${YUE2_GROOVE_SHEETSAGE_PYTHON:-${PY_SHEETSAGE2}}"
  log "Using YUE2_GROOVE_SHEETSAGE_PYTHON=${YUE2_GROOVE_SHEETSAGE_PYTHON}"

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
    check_cuda_compatibility
    install_sheetsage2_deps
    verify_environment
    log "SheetSage2 dependency restore complete."
    ;;
  --pin)
    pin_packages
    ;;
  --no-ui)
    check_cuda_compatibility
    prepare_workspace_dir
    ensure_venvs
    install_main_app_deps
    install_sheetsage2_deps
    pin_packages
    verify_environment
    install_autostart
    log "Setup complete (--no-ui mode)."
    ;;
  full|"")
    check_cuda_compatibility
    prepare_workspace_dir
    ensure_venvs
    install_main_app_deps
    install_sheetsage2_deps
    pin_packages
    verify_environment
    install_autostart
    start_ui
    ;;
  *)
    echo "Unknown option: ${MODE}"
    echo "Usage: $0 [--no-ui | --restore | --pin]"
    exit 1
    ;;
esac
