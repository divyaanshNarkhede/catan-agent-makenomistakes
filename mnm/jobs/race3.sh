#!/bin/bash
# Race 3: weight-group scales around the self-play value (lvsb) with the refitted opening, against a
# strong pool. Pool members are the dev agent with params (never two packages in one process).
cd ~/catan-agent-hackathon && source .venv/bin/activate
python -m mnm.tools.race --cands 12 --rounds 4 --games0 60 --workers 3 --seed 3 --seed0 2880000 \
  --sigma 0.25 --base '{"weights": "mnm_value_lvsb.json"}' --out mnm/runs/race3.json \
  --pool fastF=mnm/bots/fastf/agent.py \
  --pool 'v5=mnm/agent/agent.py@{"weights": "mnm_value_lvsb.json", "vs_f": {"look": true}}' \
  --pool 'v4=mnm/agent/agent.py@{"gscale": {"vp": 2.409, "prod": 1.044, "build": 0.542, "dev": 0.991, "road": 1.379, "hand": 3.289}, "w": {"disc_me": -0.344}}' \
  --pool 'lvsc=mnm/agent/agent.py@{"weights": "mnm_value_lvsc.json"}' \
  --pool 'hbot=mnm/bots/hbot/agent.py@{"vpcard_w": 120, "win_w": 1e16, "lr_w": 1e5}' \
  --pool rulebot=submissions/v0-rulebot/agent.py
