#!/usr/bin/env bash
# LFM3-1.7B zero-shot capacity probe.
# HF_HUB_DISABLE_XET: the Xet CAS backend (cas-server.xethub.hf.co) is not
# reachable through the egress proxy; this forces the classic HTTP path.
cd "$(dirname "$0")"
export HF_HUB_DISABLE_XET=1
# skip the download when the weights are already present
if [ ! -d models/LFM3-1.7B ]; then
echo "=== downloading LFM3-1.7B ==="
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('LiquidAI/LFM3-1.7B', local_dir='models/LFM3-1.7B',
                  allow_patterns=['*.json','*.safetensors','*.jinja','*.txt','*.model'],
                  max_workers=2)
" > results/dl_lfm3.log 2>&1 || { echo "DOWNLOAD FAILED"; exit 1; }
fi
echo "weights: $(du -sh models/LFM3-1.7B | cut -f1)"
echo "=== zero-shot, band task ==="
python3 score.py models/LFM3-1.7B --dtype bfloat16 --task band results/lfm3_zs_band.csv > results/lfm3_zs_band.log 2>&1
echo "=== zero-shot, binary task ==="
python3 score.py models/LFM3-1.7B --dtype bfloat16 --task binary results/lfm3_zs_binary.csv > results/lfm3_zs_binary.log 2>&1
echo "DONE"
