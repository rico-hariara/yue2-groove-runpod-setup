#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# yue2_groove & SheetSage2 Unified Setup Script (RunPod RTX 5090 / CUDA cu132)
# ==============================================================================
# Penggunaan:
#   chmod +x setup_yue2_sheetsage2.sh
#   ./setup_yue2_sheetsage2.sh              # Setup penuh + verifikasi + jalankan UI
#   ./setup_yue2_sheetsage2.sh --no-ui      # Setup penuh + verifikasi saja (tanpa UI)
#   ./setup_yue2_sheetsage2.sh --restore    # Pulihkan paket kunci .venv-sheetsage2 saja
#   ./setup_yue2_sheetsage2.sh --pin        # Simpan daftar paket kunci ke sheetsage2-pinned.txt
#
# Opsional environment variables:
#   YUE2_REPO_URL  -> URL repo yue2_groove jika ada (kosongkan/lewati jika tidak ada)
#   YUE2_HOST      -> Host UI (default: 0.0.0.0)
#   YUE2_PORT      -> Port UI (default: 7860)
#   YUE2_TAB       -> Tab awal UI (default: 1)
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
TORCHVISION_VER="0.29.2+cu132"
TRANSFORMERS_VER="4.49.0"
TOKENIZERS_VER="0.21.4"
HF_HUB_VER="0.27.1"

HOST="${YUE2_HOST:-0.0.0.0}"
PORT="${YUE2_PORT:-7860}"
TAB="${YUE2_TAB:-1}"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

ensure_uv() {
  if ! command -v uv >/dev/null 2>&1; then
    log "Menginstal uv..."
    pip install --no-cache-dir uv
  fi
}

prepare_workspace_dir() {
  mkdir -p "${WORKSPACE_DIR}"

  if [ -d "${REPO_DIR}" ]; then
    log "Direktori ${REPO_DIR} sudah ada."
    cd "${REPO_DIR}"
    return 0
  fi

  if [ -n "${REPO_URL}" ]; then
    log "Mencoba meng-clone dari ${REPO_URL}..."
    if GIT_TERMINAL_PROMPT=0 git clone "${REPO_URL}" "${REPO_DIR}"; then
      log "Berhasil meng-clone ke ${REPO_DIR}."
      cd "${REPO_DIR}"
      return 0
    else
      log "PERINGATAN: Gagal meng-clone ${REPO_URL} (mungkin tidak ada atau butuh autentikasi). Membuat folder ${REPO_DIR}..."
      mkdir -p "${REPO_DIR}"
    fi
  else
    log "YUE2_REPO_URL tidak diset; membuat folder kerja ${REPO_DIR}..."
    mkdir -p "${REPO_DIR}"
  fi

  cd "${REPO_DIR}"
}

ensure_venvs() {
  ensure_uv
  cd "${REPO_DIR}"

  if [ ! -d "${VENV_MAIN}" ]; then
    log "Membuat virtual environment utama di ${VENV_MAIN}..."
    uv venv --python 3.12 "${VENV_MAIN}" || python3 -m venv "${VENV_MAIN}"
  fi

  if [ ! -d "${VENV_SHEETSAGE2}" ]; then
    log "Membuat virtual environment SheetSage2 di ${VENV_SHEETSAGE2}..."
    uv venv --python 3.12 "${VENV_SHEETSAGE2}" || python3 -m venv "${VENV_SHEETSAGE2}"
  fi
}

install_sheetsage2_deps() {
  ensure_uv
  if [ ! -x "${PY_SHEETSAGE2}" ]; then
    log "ERROR: ${PY_SHEETSAGE2} tidak ditemukan. Jalankan tanpa --restore terlebih dahulu."
    exit 1
  fi

  log "Memasang torchvision==${TORCHVISION_VER} dari index cu132 (RTX 5090)..."
  uv pip install --no-config --python "${PY_SHEETSAGE2}" \
    --no-deps --force-reinstall \
    --index-url "${TORCH_INDEX_URL}" \
    "torchvision==${TORCHVISION_VER}"

  log "Menyelaraskan transformers==${TRANSFORMERS_VER}, tokenizers==${TOKENIZERS_VER}, huggingface-hub==${HF_HUB_VER}..."
  uv pip install --no-config --python "${PY_SHEETSAGE2}" \
    --no-deps --force-reinstall \
    "transformers==${TRANSFORMERS_VER}" \
    "tokenizers==${TOKENIZERS_VER}" \
    "huggingface-hub==${HF_HUB_VER}"
}

pin_packages() {
  ensure_uv
  if [ ! -x "${PY_SHEETSAGE2}" ]; then
    log "ERROR: ${PY_SHEETSAGE2} tidak ditemukan."
    exit 1
  fi
  log "Menyimpan daftar paket kunci ke ${PIN_FILE}..."
  uv pip freeze --no-config --python "${PY_SHEETSAGE2}" \
    | grep -E "^(torch|torchvision|transformers|tokenizers|huggingface-hub|mir-eval|pretty-midi)==" \
    > "${PIN_FILE}" || true
  cat "${PIN_FILE}"
}

verify_environment() {
  log "Memverifikasi versi paket kunci di ${VENV_SHEETSAGE2}..."
  "${PY_SHEETSAGE2}" -c "import torch, torchvision, transformers, tokenizers, huggingface_hub; print('torch:', torch.__version__, '| torchvision:', torchvision.__version__, '| transformers:', transformers.__version__, '| tokenizers:', tokenizers.__version__, '| huggingface-hub:', huggingface_hub.__version__)"
}

start_ui() {
  cd "${REPO_DIR}"
  log "Menjalankan yue2_groove web UI di ${HOST}:${PORT} (tab ${TAB})..."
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
    log "Pemulihan dependensi SheetSage2 selesai."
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
    log "Setup SheetSage2 selesai (mode --no-ui)."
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
    echo "Opsi tidak dikenal: ${MODE}"
    echo "Gunakan: $0 [--no-ui | --restore | --pin]"
    exit 1
    ;;
esac
