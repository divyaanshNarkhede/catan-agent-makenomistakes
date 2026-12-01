#!/bin/bash
# Confirm race 2's finalists on the same games c6 was confirmed on (paired comparison).
cd ~/catan-agent-hackathon && source .venv/bin/activate
R11='{"gscale": {"vp": 2.409, "prod": 1.044, "build": 0.542, "dev": 0.991, "road": 1.379, "hand": 3.289}, "w": {"disc_me": -0.344}}'
R6='{"gscale": {"vp": 1.946, "prod": 1.156, "build": 0.588, "dev": 0.948, "road": 0.619, "hand": 2.584}, "w": {"disc_me": -0.331}}'
for name in R11 R6; do
  P="${!name}"
  for s in 990000 500000; do
    python -m mnm.tools.arena --a mnm/agent/agent.py --a-params "$P" --b examples/f_agent.py \
      --games 400 --seed0 $s --workers 3 --log mnm/runs/${name}_vs_f_s$s.jsonl --quiet | sed -n '3p' | sed "s/^/[$name vs F $s] /"
  done
  python -m mnm.tools.arena --a mnm/agent/agent.py --a-params "$P" --b mnm/agent/agent.py \
    --games 400 --seed0 660000 --workers 3 --log mnm/runs/${name}_vs_v2.jsonl --quiet | sed -n '3p' | sed "s/^/[$name vs v2] /"
done
