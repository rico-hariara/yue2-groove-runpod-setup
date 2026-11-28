#!/usr/bin/env bash
set -e

cd /workspace
if [ ! -d "yue2_groove" ]; then
  git clone https://github.com/yue2-groove/yue2_groove.git /workspace/yue2_groove
fi

cd /workspace/yue2_groove

if [ ! -d ".venv-sheetsage2" ]; then
  uv venv --python 3.12 .venv-sheetsage2 || python3 -m venv .venv-sheetsage2
fi

uv pip install --no-config --python /workspace/yue2_groove/.venv-sheetsage2/bin/python \
  --no-deps --force-reinstall \
  --index-url https://download.pytorch.org/whl/cu132 \
  torchvision==0.29.2+cu132

uv pip install --no-config --python /workspace/yue2_groove/.venv-sheetsage2/bin/python \
  --no-deps --force-reinstall \
  transformers==4.49.0 \
  tokenizers==0.21.4 \
  huggingface-hub==0.27.1

echo "Setup SheetSage2 selesai."
