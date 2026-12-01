#!/bin/bash
# Teammate's v9b-pranav (v8's code, opening and win search; value = quarter-mix of lvsb, lvs6-pranav,
# rr3, r03) against v8-divyaansh: exact packages (identical modules, so one process is safe).
# Head-to-head on 4 fresh seed sets (2100000-2130000), vs real F on 2 (both packages), then the
# held-out final-check set (seed0 9900000, key final-check-divyaansh). Laptop, 400/800 games.
cd "$(dirname "$0")/../.."
V9=mnm/bots/v9b-pranav-test/agent.py; V8=v8-divyaansh/agent.py
run() {  # tag a b seed [extra]
  f=mnm/runs/v9b_$1_$4-divyaansh
  PYTHONHASHSEED=0 .venv/bin/python -m mnm.tools.arena --a $2 --b $3 --seed0 $4 ${5:---games 400} \
    --workers 14 --quiet --log $f.jsonl > $f.txt
  echo "[$1 $4] $(sed -n '3p' $f.txt) | $(grep -A1 "^A's clock" $f.txt | tail -1 | cut -c1-80)"
}
for s in 2100000 2110000 2120000 2130000; do run v9b_vs_v8 $V9 $V8 $s; done
for s in 2100000 2110000; do run v9b_vs_f $V9 examples/f_agent.py $s; run v8_vs_f $V8 examples/f_agent.py $s; done
run v9b_vs_v8_heldout $V9 $V8 9900000 "--games 800 --key final-check-divyaansh --chunk 100"
