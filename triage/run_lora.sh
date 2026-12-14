#!/usr/bin/env bash
# Wait for the prefix cache to finish, then train. The two cannot co-reside
# comfortably in 8 GB, and the trainer needs the full cache to split properly.
set -u
cd "$(dirname "$0")"

while pgrep -f "cache_prefix.py" > /dev/null; do sleep 10; done
echo "cache done: $(ls cache/prefix | wc -l) prefixes"

python3 train_lora_d1.py --epochs 3 --bs 8 --lr 2e-4 --max-minutes 150
