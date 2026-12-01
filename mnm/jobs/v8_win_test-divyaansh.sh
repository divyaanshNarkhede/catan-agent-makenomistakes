#!/bin/bash
# v8 win search: v7-divyaansh's profile with win_search on vs the same without, head-to-head on 4 fresh
# seed sets, and both vs fast F on 2 (Divyaansh's laptop, 400 games each).
cd "$(dirname "$0")/../.."
V7='{"weights": "mnm_value_mix1.json", "opening": {"open_mode": "lookahead", "open_score": "lin", "open_road": "f", "open_weights": "mnm_open_weights_v7b-divyaansh.json"}'
run() {  # tag a-params b-path b-params seed
  f=mnm/runs/v8win_$1_$5-divyaansh
  PYTHONHASHSEED=0 .venv/bin/python -m mnm.tools.arena --a mnm/agent/agent.py --a-params "$2" --b $3 \
    ${4:+--b-params "$4"} --seed0 $5 --games 400 --workers 14 --quiet --log $f.jsonl > $f.txt
  echo "[$1 $5] $(sed -n '3p' $f.txt) | $(grep -A1 "^A's clock" $f.txt | tail -1 | cut -c1-110)"
}
for s in 1600000 1610000 1620000 1630000; do
  run win_vs_v7 "$V7, \"win_search\": true}" mnm/agent/agent.py "$V7}" $s
done
for s in 1600000 1610000; do
  run win_vs_fastf "$V7, \"win_search\": true}" mnm/bots/fastf/agent.py "" $s
  run v7_vs_fastf "$V7}" mnm/bots/fastf/agent.py "" $s
done
