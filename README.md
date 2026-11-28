# YUE2 Groove & SheetSage2 RunPod Setup

## Table of Contents

* [Why This Setup Script Exists](#why-this-setup-script-exists)
* [Single Copy-Paste Command for RunPod](#single-copy-paste-command-for-runpod)
  * [Optional Script Modes](#optional-script-modes)
* [What the Setup Script Does](#what-the-setup-script-does)
  * [Technical Execution Order](#technical-execution-order)
* [Automatic Restart Recovery (Auto-Start)](#automatic-restart-recovery-auto-start)
* [Creating a Beginner-Friendly RunPod Pod](#creating-a-beginner-friendly-runpod-pod)
  * [Optional Environment Variables](#optional-environment-variables)
* [Keeping Up With Future AI & System Updates](#keeping-up-with-future-ai--system-updates)

## Why This Setup Script Exists

Running AI music generation and audio transcription tools locally often demands expensive hardware and hours of troubleshooting Linux packages, Python environments, and CUDA wheel mismatches. This repository is built specifically for beginners and everyday music creators who are not comfortable navigating Linux internals, Python virtual environments, or dependency conflicts.

By renting a cloud GPU on RunPod only when you want to create, anyone can enjoy **YUE2 Groove** without buying an expensive local GPU or memorizing complicated terminal workflows. Once the environment is ready, you can not only **generate brand-new music from scratch**, but also **create unlimited covers and remixes** using built-in audio transcription workflows.

## Single Copy-Paste Command for RunPod

Open your pod's **Web Terminal** (or SSH session) and paste this single line to clone or update this repository, normalize line endings, validate syntax, and run the complete setup:

```bash
bash -lc 'set -euo pipefail; cd /workspace; if [ ! -d /workspace/yue2-groove-runpod-setup/.git ]; then git clone https://github.com/rico-hariara/yue2-groove-runpod-setup.git /workspace/yue2-groove-runpod-setup; else git -C /workspace/yue2-groove-runpod-setup fetch --all --prune && git -C /workspace/yue2-groove-runpod-setup reset --hard origin/main; fi; sed -i "s/\r$//" /workspace/yue2-groove-runpod-setup/setup_yue2_sheetsage2.sh; bash -n /workspace/yue2-groove-runpod-setup/setup_yue2_sheetsage2.sh; chmod +x /workspace/yue2-groove-runpod-setup/setup_yue2_sheetsage2.sh; /workspace/yue2-groove-runpod-setup/setup_yue2_sheetsage2.sh'
```

### Optional Script Modes

Once `setup_yue2_sheetsage2.sh` is downloaded, you can also run specific modes directly:

| Command | Purpose |
| :--- | :--- |
| `./setup_yue2_sheetsage2.sh` | Full setup, environment verification, auto-start configuration, and web UI launch on port `7860`. |
| `./setup_yue2_sheetsage2.sh --no-ui` | Full setup, verification, and auto-start configuration without launching the web UI immediately. |
| `./setup_yue2_sheetsage2.sh --restore` | Reinstall and re-verify core `.venv-sheetsage2` packages. |
| `./setup_yue2_sheetsage2.sh --pin` | Export pinned `.venv-sheetsage2` package versions to `sheetsage2-pinned.txt`. |

## What the Setup Script Does

The `setup_yue2_sheetsage2.sh` script automates the entire environment build inside `/workspace` so you can focus on making music instead of debugging installation errors.

### Technical Execution Order

1. **Early CUDA & GPU Check:** Verifies `nvidia-smi` and GPU availability up front and stops immediately if the pod lacks a working GPU or CUDA runtime.
2. **Workspace & Repository Sync:** Clones or updates `/workspace/yue2_groove` (`deadjoe/yue2_groove`) and `/workspace/YuE` (`multimodal-art-projection/YuE`).
3. **Isolated Python 3.12 Environments:** Creates two clean virtual environments inside `/workspace/yue2_groove` using `uv` (with `UV_LINK_MODE=copy` to prevent cross-filesystem hardlink warnings on `/workspace`):
   * `.venv` for the main YUE2 Groove web app and YuE.
   * `.venv-sheetsage2` for isolated SheetSage2 audio transcription.
4. **GPU-Aligned Dependencies & Runtime Helpers:**
   * Installs `YuE`, `yue2_groove`, `hf_transfer`, and `cu128` PyTorch wheels (`torch`, `torchvision`, `torchaudio`) into `.venv`.
   * Installs the matching `cu128` PyTorch stack, core runtime packages, `hf_transfer`, `pretty_midi`, `mir_eval`, and pinned `transformers`, `tokenizers`, and `huggingface-hub` versions into `.venv-sheetsage2`.
5. **Transcription Wiring, Verification, Auto-Start & UI Launch:** Exports `YUE2_GROOVE_SHEETSAGE_PYTHON` pointing to `.venv-sheetsage2/bin/python`, saves pinned versions to `sheetsage2-pinned.txt`, verifies CUDA and package imports across both environments, installs the persistent auto-start launcher, and launches the web interface on `0.0.0.0:7860` (unless `--no-ui` is used).

## Automatic Restart Recovery (Auto-Start)

If your pod restarts—for example after running out of memory during a heavy generation or transcription job—you do not want to lose time reopening the terminal and typing startup commands again before accessing **HTTP Service [Port 7860]**.

* **Persistent Launcher in `/workspace`:** The setup script creates `/workspace/start_yue2_groove.sh` on the persistent `/workspace` volume disk, preconfigured with `UV_LINK_MODE=copy` and `YUE2_GROOVE_SHEETSAGE_PYTHON`, and hooks it into startup scripts (`/root/.bashrc` and `/etc/rc.local` when present) so it launches in the background without starting duplicate instances if port `7860` is already active.
* **Allow Time for Model Preload:** After a pod restarts, the launcher waits for GPU readiness and begins preloading models in the background. If opening **Connect → Connect to HTTP Service [Port 7860]** immediately shows a temporary connection error, wait a moment for model loading to finish and refresh the page.
* **Checking Auto-Start Logs:** To inspect background startup progress or troubleshoot after a restart, open the terminal and run:

```bash
tail -n 30 /workspace/yue2_groove_ui.log
```

## Creating a Beginner-Friendly RunPod Pod

To avoid missing system libraries, disk-full errors, or unreachable web UI ports, configure your RunPod pod with these recommended settings:

* **Template Selection:** Choose an official **RunPod PyTorch** template (such as a recent PyTorch + CUDA 12.8+ image) so NVIDIA container drivers, Python, and base system tools are preinstalled.
* **GPU Recommendation:** Select an NVIDIA GPU with **at least 24 GB of VRAM**—such as an **RTX 3090** or **RTX 4090** for cost-effective sessions, or **RTX 5000 Ada**, **L40S**, or **A100** when available—so both music generation and transcription models load comfortably.
* **Volume Disk (`/workspace`):** Set to **80 GB** so `/workspace` has ample persistent space for the repositories (`yue2_groove` and `YuE`), both Python 3.12 virtual environments (`.venv` and `.venv-sheetsage2`), downloaded Hugging Face model weights, and your generated songs, covers, and remixes.
* **Container Disk:** Set to **50 GB** to provide plenty of temporary headroom for OS files, package caches, and build artifacts during installation.
* **Exposed HTTP Port (`7860`):** Add **HTTP Port `7860`** under the pod's exposed HTTP ports (`YUE2_PORT` defaults to `7860` and `YUE2_HOST` defaults to `0.0.0.0`). Once the terminal shows that model preloading is complete and the server is running, open the UI from your RunPod dashboard via **Connect → Connect to HTTP Service [Port 7860]**.

### Optional Environment Variables

You can override defaults before invoking the script if needed:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `YUE2_REPO_URL` | `https://github.com/deadjoe/yue2_groove.git` | Source repository URL for `yue2_groove`. |
| `YUE_REPO_URL` | `https://github.com/multimodal-art-projection/YuE.git` | Source repository URL for `YuE`. |
| `YUE_DIR` | `/workspace/YuE` | Local directory where `YuE` is cloned. |
| `YUE2_TORCH_INDEX_URL` | `https://download.pytorch.org/whl/cu128` | PyTorch wheel index URL (`cu128` by default). |
| `YUE2_GROOVE_SHEETSAGE_PYTHON` | `/workspace/yue2_groove/.venv-sheetsage2/bin/python` | Python executable used by SheetSage2 transcription. |
| `YUE2_HOST` / `YUE2_PORT` | `0.0.0.0` / `7860` | Web UI bind address and port. |

## Keeping Up With Future AI & System Updates

This setup script works cleanly against the current upstream repositories, and running the single copy-paste command automatically pulls the latest changes whenever this repository is updated. However, because AI frameworks, Hugging Face model repositories, PyTorch wheels, and RunPod base images evolve rapidly, future upstream changes may require updates to package pins or setup steps.

**Always check this repository for script updates before launching a new session or troubleshooting unexpected errors.**
