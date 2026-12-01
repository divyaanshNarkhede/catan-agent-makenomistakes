#!/bin/bash
# v8 win search, cheap setting (win_need 2, depth 3, 8 ms): same games as v8_win_test-divyaansh.sh.
cd "$(dirname "$0")/../.."
V7='{"weights": "mnm_value_mix1.json", "opening": {"open_mode": "lookahead", "open_score": "lin", "open_road": "f", "open_weights": "mnm_open_weights_v7b-divyaansh.json"}'
W='"win_search": true, "win_need": 2, "win_depth": 3, "win_max_s": 0.008'
run() {  # tag a-params b-path b-params seed
  f=mnm/runs/v8winc_$1_$5-divyaansh
  PYTHONHASHSEED=0 .venv/bin/python -m mnm.tools.arena --a mnm/agent/agent.py --a-params "$2" --b $3 \
    ${4:+--b-params "$4"} --seed0 $5 --games 400 --workers 14 --quiet --log $f.jsonl > $f.txt
  echo "[$1 $5] $(sed -n '3p' $f.txt) | $(grep -A1 "^A's clock" $f.txt | tail -1 | cut -c1-110)"
}
for s in 1600000 1610000 1620000 1630000; do run winc_vs_v7 "$V7, $W}" mnm/agent/agent.py "$V7}" $s; done
for s in 1600000 1610000; do run winc_vs_fastf "$V7, $W}" mnm/bots/fastf/agent.py "" $s; done
