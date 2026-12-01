#!/bin/bash
# Overfitting check: the exact submission packages on boards AND dice never used for any choice
# (seed0 7100000, a new dice key). 100 games per agent process, so the F detector behaves as in
# scoring (one process for all games).
cd ~/catan-agent-hackathon && source .venv/bin/activate
K="heldout-key-not-used-for-tuning"
A="--games 800 --seed0 7100000 --key $K --workers 4 --chunk 100 --quiet"
for v in v2 v3 v5; do
  python -m mnm.tools.arena --a mnm/submit/$v/agent.py --b examples/f_agent.py $A \
    --log mnm/runs/heldout_${v}_vs_f.jsonl | sed -n '3p' | sed "s/^/[$v vs F] /"
done
python -m mnm.tools.arena --a mnm/submit/v5/agent.py --b mnm/submit/v2/agent.py $A \
  --log mnm/runs/heldout_v5_vs_v2.jsonl | sed -n '3p' | sed "s/^/[v5 vs v2] /"
python -m mnm.tools.arena --a mnm/submit/v5/agent.py --b submissions/v0-rulebot/agent.py $A \
  --log mnm/runs/heldout_v5_vs_rulebot.jsonl | sed -n '3p' | sed "s/^/[v5 vs rulebot] /"
python -m mnm.tools.arena --a mnm/submit/v2/agent.py --b submissions/v0-rulebot/agent.py $A \
  --log mnm/runs/heldout_v2_vs_rulebot.jsonl | sed -n '3p' | sed "s/^/[v2 vs rulebot] /"
