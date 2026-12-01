#!/bin/bash
# v8 openings (v8o: all 45k opening games; v8n: the 29k non-F games) with the MIX value, against
# v7-divyaansh's profile (v7b opening) head-to-head on 4 fresh seed sets, and vs fast F and rulebot
# on 2 (v7 on the same games). Divyaansh's laptop, 400 games each.
cd "$(dirname "$0")/../.."
op() { echo "{\"weights\": \"mnm_value_mix1.json\", \"opening\": {\"open_mode\": \"lookahead\", \"open_score\": \"lin\", \"open_road\": \"f\", \"open_weights\": \"mnm_open_weights_$1-divyaansh.json\"}}"; }
run() {  # tag params opponent opp-params seed
  f=mnm/runs/v8op_$1_$5-divyaansh
  PYTHONHASHSEED=0 .venv/bin/python -m mnm.tools.arena --a mnm/agent/agent.py --a-params "$2" --b $3 \
    ${4:+--b-params "$4"} --seed0 $5 --games 400 --workers 14 --quiet --log $f.jsonl > $f.txt
  echo "[$1 $5] $(sed -n '3p' $f.txt)"
}
for o in v8o v8n; do
  for s in 1700000 1710000 1720000 1730000; do run ${o}_vs_v7 "$(op $o)" mnm/agent/agent.py "$(op v7b)" $s; done
done
for s in 1700000 1710000; do
  for o in v7b v8o v8n; do
    run ${o}_vs_fastf "$(op $o)" mnm/bots/fastf/agent.py "" $s
    run ${o}_vs_rulebot "$(op $o)" submissions/v0-rulebot/agent.py "" $s
  done
done
