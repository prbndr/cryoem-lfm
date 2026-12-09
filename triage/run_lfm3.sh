#!/usr/bin/env bash
# LFM3-1.7B zero-shot capacity probe. Restarted after the container reclaim
# killed the band LoRA at step 30/284.
cd "$(dirname "$0")"
echo "=== downloading LFM3-1.7B ==="
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('LiquidAI/LFM3-1.7B', local_dir='models/LFM3-1.7B',
                  allow_patterns=['*.json','*.safetensors','*.jinja','*.txt','*.model'])
" > results/dl_lfm3.log 2>&1 || { echo "DOWNLOAD FAILED"; exit 1; }
echo "=== zero-shot, band task ==="
python3 score.py models/LFM3-1.7B --task band results/lfm3_zs_band.csv > results/lfm3_zs_band.log 2>&1
echo "=== zero-shot, binary task ==="
python3 score.py models/LFM3-1.7B --task binary results/lfm3_zs_binary.csv > results/lfm3_zs_binary.log 2>&1
echo "DONE"
