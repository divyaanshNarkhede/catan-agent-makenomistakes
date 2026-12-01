#!/bin/bash
# Fit round-2 self-play values, then a round robin of the candidates (all with the refitted opening).
cd ~/catan-agent-hackathon && source .venv/bin/activate
python -m mnm.tools.train mnm/runs/data_self2.npz --out mnm/agent/mnm_value_lvsc.json | grep -E "samples|val log"
python -m mnm.tools.train mnm/runs/data_self.npz mnm/runs/data_self2.npz --out mnm/agent/mnm_value_lvsd.json | grep -E "samples|val log"
R11='{"gscale": {"vp": 2.409, "prod": 1.044, "build": 0.542, "dev": 0.991, "road": 1.379, "hand": 3.289}, "w": {"disc_me": -0.344}}'
python -m mnm.tools.tournament --games 300 --workers 5 --seed0 3770000 --log mnm/runs/rr2.jsonl \
  --bot fastF=mnm/bots/fastf/agent.py \
  --bot v2o=mnm/agent/agent.py \
  --bot "v4=mnm/agent/agent.py@$R11" \
  --bot 'lvsb=mnm/agent/agent.py@{"weights": "mnm_value_lvsb.json"}' \
  --bot 'lvsc=mnm/agent/agent.py@{"weights": "mnm_value_lvsc.json"}' \
  --bot 'lvsd=mnm/agent/agent.py@{"weights": "mnm_value_lvsd.json"}' | tail -16
