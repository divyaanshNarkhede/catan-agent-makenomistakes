#!/bin/bash
# Pre-upload gates for v8-divyaansh (built on Divyaansh's laptop, copied to mnm/submit/v8-divyaansh):
# official script (seed0 600000, 300 games), held-out (seed0 7100000 + held-out key, 800 games) vs real
# F and head-to-head vs the v7, v6n and v5 packages, and vs rulebot.
cd ~/catan-agent-hackathon && source .venv/bin/activate
N=v8-divyaansh
python -m catan_kit.evaluate --a mnm/submit/$N/agent.py --b examples/f_agent.py --games 300 --seed0 600000 \
  > mnm/runs/official_$N.log 2>&1
tail -9 mnm/runs/official_$N.log
K="heldout-key-not-used-for-tuning"
A="--games 800 --seed0 7100000 --key $K --workers 8 --quiet --chunk 100"
h() {
  python -m mnm.tools.arena --a mnm/submit/$N/agent.py --b $2 $A --log mnm/runs/heldout_${N}_vs_$1.jsonl \
    > mnm/runs/heldout_${N}_vs_$1.txt
  echo "[$N vs $1, held-out] $(sed -n '3p' mnm/runs/heldout_${N}_vs_$1.txt) | $(grep -A1 "^A's clock" mnm/runs/heldout_${N}_vs_$1.txt | tail -1 | cut -c1-100)"
}
h f examples/f_agent.py
h v7 mnm/submit/v7-divyaansh/agent.py
h v6n mnm/submit/v6n-divyaansh/agent.py
h v5 mnm/submit/v5/agent.py
h rulebot submissions/v0-rulebot/agent.py
