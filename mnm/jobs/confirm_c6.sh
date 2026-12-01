#!/bin/bash
# Confirm race1's winner (candidate 6) on games it was not selected on.
cd ~/catan-agent-hackathon && source .venv/bin/activate
C6='{"gscale": {"vp": 1.937, "prod": 1.094, "build": 0.625, "dev": 0.84, "road": 1.536, "hand": 2.74}, "w": {"disc_me": -0.308}}'
for s in 990000 500000; do
  python -m mnm.tools.arena --a mnm/agent/agent.py --a-params "$C6" --b examples/f_agent.py \
    --games 400 --seed0 $s --workers 2 --log mnm/runs/c6_vs_f_s$s.jsonl --quiet | sed -n '3,5p' | sed "s/^/[c6 vs F $s] /"
done
python -m mnm.tools.arena --a mnm/agent/agent.py --a-params "$C6" --b mnm/agent/agent.py \
  --games 400 --seed0 660000 --workers 2 --log mnm/runs/c6_vs_v2.jsonl --quiet | sed -n '3,5p' | sed "s/^/[c6 vs v2] /"
