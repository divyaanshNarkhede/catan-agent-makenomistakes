#!/bin/bash
# League evolution, race 2: neighbours of race 1's winner (c6), against a pool weighted toward strong
# opponents (a trained bot like O is closer to our own agents than to F). Candidate 0 is c6,
# candidate 1 is v2 (the agent's defaults).
cd ~/catan-agent-hackathon && source .venv/bin/activate
C6='{"gscale": {"vp": 1.937, "prod": 1.094, "build": 0.625, "dev": 0.84, "road": 1.536, "hand": 2.74}, "w": {"disc_me": -0.308}}'
python -m mnm.tools.race --cands 12 --rounds 4 --games0 60 --workers 3 --seed 2 --seed0 1880000 \
  --sigma 0.25 --base "$C6" --with-default --out mnm/runs/race2.json \
  --pool fastF=mnm/bots/fastf/agent.py \
  --pool v2=mnm/agent/agent.py \
  --pool "c6=mnm/agent/agent.py@$C6" \
  --pool 'hbot=mnm/bots/hbot/agent.py@{"vpcard_w": 120, "win_w": 1e16, "lr_w": 1e5}' \
  --pool rulebot=submissions/v0-rulebot/agent.py
