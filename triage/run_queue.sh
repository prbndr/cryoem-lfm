#!/usr/bin/env bash
# Runs after the band job finishes. Each stage logs to results/.
cd "$(dirname "$0")"
while pgrep -f "train.py --task band" > /dev/null; do sleep 60; done
while pgrep -f "score.py models/LFM2-350M --adapter adapters/lfm350-band" > /dev/null; do sleep 60; done
while pgrep -f "score.py models/LFM2-350M --task band" > /dev/null; do sleep 60; done
echo "=== stage 2: binary, CTF-only prompt, all training rows ==="
python3 train.py --task binary --features ctf --n 0 --epochs 1 --out adapters/lfm350-ctf > results/train_ctf.log 2>&1
python3 score.py models/LFM2-350M --adapter adapters/lfm350-ctf --task binary --features ctf results/ctf_ft.csv > results/ctf_ft.log 2>&1
echo "=== stage 3: LFM3-1.7B zero-shot capacity probe ==="
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('LiquidAI/LFM3-1.7B', local_dir='models/LFM3-1.7B',
                  allow_patterns=['*.json','*.safetensors','*.jinja','*.txt','*.model'])
" > results/dl_lfm3.log 2>&1
python3 score.py models/LFM3-1.7B --task band results/lfm3_zs.csv > results/lfm3_zs.log 2>&1
echo "ALL DONE"
