#!/bin/bash
# Round 1: v2 against every other bot we have (forks' current best settings), fresh seeds.
cd ~/catan-agent-hackathon && source .venv/bin/activate
python -m mnm.tools.tournament --games 200 --workers 3 --only-vs v2 --log mnm/runs/tourney1.jsonl \
  --bot v2=mnm/agent/agent.py \
  --bot 'v1=mnm/agent/agent.py@{"opening": null}' \
  --bot F=examples/f_agent.py \
  --bot 'hbot=mnm/bots/hbot/agent.py@{"vpcard_w": 120, "win_w": 1e16, "lr_w": 1e5}' \
  --bot 'sbot3=mnm/bots/sbot/agent.py@{"depth": 3}' \
  --bot 'obot=mnm/bots/obot/agent.py@{"open_mode": "lookahead", "open_score": "lin"}' \
  --bot rulebot=submissions/v0-rulebot/agent.py
