#!/bin/bash
# v9 candidates: v8 with its opening score replaced by an average of opening fits (less variance than
# any single fit): avg3 = v2a + v7b + v8o, avg2 = v7b + v8o. Win search as v8. Head-to-head vs v8's
# profile on 4 seed sets never used before (1800000-1830000), vs fast F and rulebot on 2. Laptop.
cd "$(dirname "$0")/../.."
W='"win_search": true, "win_need": 2, "win_depth": 3, "win_max_s": 0.008'
op() { echo "{\"weights\": \"mnm_value_mix1.json\", \"opening\": {\"open_mode\": \"lookahead\", \"open_score\": \"lin\", \"open_road\": \"f\", \"open_weights\": \"mnm_open_weights_$1.json\"}, $W}"; }
run() {  # tag params opponent opp-params seed
  f=mnm/runs/v9op_$1_$5-divyaansh
  PYTHONHASHSEED=0 .venv/bin/python -m mnm.tools.arena --a mnm/agent/agent.py --a-params "$2" --b $3 \
    ${4:+--b-params "$4"} --seed0 $5 --games 400 --workers 14 --quiet --log $f.jsonl > $f.txt
  echo "[$1 $5] $(sed -n '3p' $f.txt)"
}
V8="$(op v8o-divyaansh)"
for o in avg3 avg2; do
  for s in 1800000 1810000 1820000 1830000; do run ${o}_vs_v8 "$(op $o-divyaansh)" mnm/agent/agent.py "$V8" $s; done
done
for s in 1800000 1810000; do
  for o in v8o avg3 avg2; do
    run ${o}_vs_fastf "$(op $o-divyaansh)" mnm/bots/fastf/agent.py "" $s
    run ${o}_vs_rulebot "$(op $o-divyaansh)" submissions/v0-rulebot/agent.py "" $s
  done
done
