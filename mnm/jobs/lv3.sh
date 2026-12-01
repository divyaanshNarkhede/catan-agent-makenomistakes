#!/bin/bash
# Policy iteration, step 1: refit on F-vs-F plus LV1-vs-F positions, then play F.
cd ~/catan-agent-hackathon && source .venv/bin/activate
python -m mnm.tools.train mnm/runs/data_f2.npz mnm/runs/data_lv1.npz --out mnm/agent/mnm_value_lv3.json | head -8
python -m mnm.tools.arena --a mnm/agent/agent.py --a-params '{"weights": "mnm_value_lv3.json"}' \
  --b examples/f_agent.py --games 400 --workers 2 --log mnm/runs/lv3_vs_f.jsonl --quiet | head -24
