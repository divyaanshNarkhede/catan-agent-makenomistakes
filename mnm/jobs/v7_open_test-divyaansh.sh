#!/bin/bash
# v7 openings refitted away from F (v7a: self-play + rulebot; v7s: self-play; v7b: those + the
# original v2-vs-fast-F data), each with v6n-divyaansh's value (MIX), against v6n (head-to-head,
# 4 fresh seed sets), fast F and rulebot (2 seed sets). Divyaansh's laptop, 400 games per run.
cd "$(dirname "$0")/../.."
MIX='{"weights": "mnm_value_mix1.json"}'
op() { echo "{\"weights\": \"mnm_value_mix1.json\", \"opening\": {\"open_mode\": \"lookahead\", \"open_score\": \"lin\", \"open_road\": \"f\", \"open_weights\": \"mnm_open_weights_$1-divyaansh.json\"}}"; }
run() {  # tag params opponent opp-params seed
  f=mnm/runs/v7op_$1_$5-divyaansh
  PYTHONHASHSEED=0 .venv/bin/python -m mnm.tools.arena --a mnm/agent/agent.py --a-params "$2" --b $3 \
    ${4:+--b-params "$4"} --seed0 $5 --games 400 --workers 14 --quiet --log $f.jsonl > $f.txt
  echo "[$1 $5] $(sed -n '3p' $f.txt)"
}
for o in v7a v7s v7b; do
  for s in 1350000 1360000 1370000 1380000; do run ${o}_vs_v6n "$(op $o)" mnm/agent/agent.py "$MIX" $s; done
done
for s in 1350000 1360000; do
  run v6n_vs_fastf "$MIX" mnm/bots/fastf/agent.py "" $s
  run v6n_vs_rulebot "$MIX" submissions/v0-rulebot/agent.py "" $s
  for o in v7a v7s v7b; do
    run ${o}_vs_fastf "$(op $o)" mnm/bots/fastf/agent.py "" $s
    run ${o}_vs_rulebot "$(op $o)" submissions/v0-rulebot/agent.py "" $s
  done
done
