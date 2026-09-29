#!/usr/bin/env bash
# Provisions a fresh Linux CUDA cloud box (Vast.ai / RunPod / similar) to
# resume the Model Collapse accumulate-regime run. Run from the project root
# after uploading code + runs/phase1_accumulate/.
set -euo pipefail

python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip

# torch needs its own CUDA-bundled wheel index -- plain PyPI's torch is CPU-only.
pip install torch==2.3.0 torchvision==0.18.0 torchaudio==2.3.0 \
    --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt

python3 -c "
import torch
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('Device:', torch.cuda.get_device_name(0))
    print('VRAM (GB):', round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))
"

# Full import chain loop.py needs at runtime -- catches version-skew crashes
# (e.g. wandb/numpy incompatibility) here rather than after tmux + launch.
python3 -c "import loop; print('loop.py import chain OK')"

echo ""
echo "Setup complete. Activate with: source .venv/bin/activate"
echo "Resume training with: python loop.py   (NOT run_loop.py -- that's the Windows-only DLL shim)"
