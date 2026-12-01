#!/bin/bash
# v7-divyaansh = v6n-divyaansh's value (MIX) + the opening refitted away from F (v7b: self-play +
# rulebot + the original vs-F data), no F lookahead. Build, then the pre-upload gates:
# official script (seed0 600000, 300 games), held-out (seed0 7100000 + held-out key, 800 games) vs
# real F, vs the v6n-divyaansh and v5 packages, vs rulebot. v7 loads first in each arena process
# (v6n's modules are identical code; v5 then uses the 83-feature core, lvsb as a prefix).
cd ~/catan-agent-hackathon && source .venv/bin/activate
N=v7-divyaansh
python -m mnm.tools.build_submission --src mnm/agent --name $N --weights mnm_value_mix1.json \
  --config '{"opening": {"open_mode": "lookahead", "open_score": "lin", "open_road": "f", "open_weights": "mnm_open_weights_v7b-divyaansh.json"}}'
python -m catan_kit.evaluate --a mnm/submit/$N/agent.py --b examples/f_agent.py --games 300 --seed0 600000 \
  > mnm/runs/official_$N.log 2>&1
tail -9 mnm/runs/official_$N.log
K="heldout-key-not-used-for-tuning"
A="--games 800 --seed0 7100000 --key $K --workers 8 --quiet --chunk 100"
h() {  # tag opponent
  python -m mnm.tools.arena --a mnm/submit/$N/agent.py --b $2 $A --log mnm/runs/heldout_${N}_vs_$1.jsonl \
    > mnm/runs/heldout_${N}_vs_$1.txt
  echo "[$N vs $1, held-out] $(sed -n '3p' mnm/runs/heldout_${N}_vs_$1.txt) | $(grep -A1 "^A's clock" mnm/runs/heldout_${N}_vs_$1.txt | tail -1 | cut -c1-100)"
}
h f examples/f_agent.py
h v6n mnm/submit/v6n-divyaansh/agent.py
h v5 mnm/submit/v5/agent.py
h rulebot submissions/v0-rulebot/agent.py
