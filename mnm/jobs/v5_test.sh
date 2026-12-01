#!/bin/bash
# v5 = lvsb + refitted opening, with mbot's F-reply lookahead switched on once F is identified.
# Paired against lvsb without it, real F, two seed sets; then head-to-head vs v4 (non-F: look stays off).
cd ~/catan-agent-hackathon && source .venv/bin/activate
B='{"weights": "mnm_value_lvsb.json"}'
V5='{"weights": "mnm_value_lvsb.json", "vs_f": {"look": true}}'
R11='{"gscale": {"vp": 2.409, "prod": 1.044, "build": 0.542, "dev": 0.991, "road": 1.379, "hand": 3.289}, "w": {"disc_me": -0.344}}'
for s in 990000 500000; do
  python -m mnm.tools.arena --a mnm/agent/agent.py --a-params "$B" --b examples/f_agent.py \
    --games 400 --seed0 $s --workers 4 --log mnm/runs/lvsb_vs_f_s$s.jsonl --quiet | sed -n '3p' | sed "s/^/[lvsb vs F $s] /"
  python -m mnm.tools.arena --a mnm/agent/agent.py --a-params "$V5" --b examples/f_agent.py \
    --games 400 --seed0 $s --workers 4 --log mnm/runs/v5_vs_f_s$s.jsonl --quiet | sed -n '3p;/^A.s clock/,+1p' | sed "s/^/[v5 vs F $s] /"
done
python -m mnm.tools.arena --a mnm/agent/agent.py --a-params "$V5" --b mnm/agent/agent.py --b-params "$R11" \
  --games 400 --seed0 670000 --workers 4 --log mnm/runs/v5_vs_v4.jsonl --quiet | sed -n '3p' | sed "s/^/[v5 vs v4] /"
