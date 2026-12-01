#!/bin/bash
# v6 batch 3 (14:15 IST): the F-only lookahead with the MIX value, and the detector deciding after the
# first game's opening (oppid_min_checks 2) vs the current 6, against the REAL F. --chunk 4 builds a
# fresh agent every 4 games (the short-process case the leaderboard CPU suggests); --chunk 100 is
# one long process. Seeds 1250000 / 1260000, 400 games per run.
cd ~/catan-agent-hackathon && source .venv/bin/activate
M='"weights": "mnm_value_mix1.json"'
G="--games 400 --workers 3 --quiet"
run() {  # name params chunk seed
  python -m mnm.tools.arena --a mnm/agent/agent.py --a-params "$2" --b examples/f_agent.py \
    --chunk $3 --seed0 $4 $G --log mnm/runs/v6b3_$1_$4.jsonl > mnm/runs/v6b3_$1_$4.txt
  echo "[$1 $4] $(sed -n '3p' mnm/runs/v6b3_$1_$4.txt) | $(grep -A1 "^A's clock" mnm/runs/v6b3_$1_$4.txt | tail -1 | cut -c1-90)"
}
for s in 1250000 1260000; do
  run nolook_c4 "{$M}" 4 $s
  run min6_c4 "{$M, \"vs_f\": {\"look\": true}}" 4 $s
  run min2_c4 "{$M, \"vs_f\": {\"look\": true}, \"oppid_min_checks\": 2}" 4 $s
  run min2_c100 "{$M, \"vs_f\": {\"look\": true}, \"oppid_min_checks\": 2}" 100 $s
done
