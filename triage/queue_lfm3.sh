#!/usr/bin/env bash
# Run the LFM3 probe once d1 is finished.
#
# Both models cannot be resident at once: d1-2B in bfloat16 is about 4GB and
# LFM3-1.7B in bfloat16 is about 3.4GB, against 7GB of RAM. Running them
# together is what killed the first attempt, in a different way.
cd "$(dirname "$0")"
while pgrep -f score_d1 >/dev/null; do sleep 20; done
echo "=== d1 done, starting LFM3 ==="
./run_lfm3.sh
