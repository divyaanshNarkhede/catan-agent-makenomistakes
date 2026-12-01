#!/bin/bash
# Phase-interaction linear value (every feature also times (vp_me + vp_op)/20), on the F-vs-F data,
# played with the v2 setup (disc override + obot opening), paired seeds 990000.
cd ~/catan-agent-hackathon && source .venv/bin/activate
python -m mnm.tools.train mnm/runs/data_f2.npz --phase --out mnm/agent/mnm_value_ph1.json | head -9
python -m mnm.tools.arena --a mnm/agent/agent.py --a-params '{"weights": "mnm_value_ph1.json"}' \
  --b examples/f_agent.py --games 400 --workers 2 --log mnm/runs/ph1_vs_f.jsonl --quiet | head -18
