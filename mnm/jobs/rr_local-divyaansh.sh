#!/bin/bash
# Round robin (pruned to save time: slow sbot3/mbot and the near-duplicate v1, v2, v6 dropped)
# on Divyaansh's laptop (16 cores), 200 games per pair, fresh
# seed0 1500000, the tournament tool's robustness = mean over the worse half of opponents.
# Our own versions run as profiles of the dev agent (mnm/agent, 83-feature core): packages would
# share module names inside the reused worker processes.
cd "$(dirname "$0")/../.."
R11='{"weights": "mnm_value_lv2a.json", "gscale": {"vp": 2.409, "prod": 1.044, "build": 0.542, "dev": 0.991, "road": 1.379, "hand": 3.289}, "w": {"disc_me": -0.344}}'
PYTHONHASHSEED=0 .venv/bin/python -m mnm.tools.tournament --games 200 --seed0 1500000 --workers 14 \
  --log mnm/runs/rr_local-divyaansh.jsonl \
  --bot F=examples/f_agent.py \
  --bot rulebot=submissions/v0-rulebot/agent.py \
  --bot 'hbot=mnm/bots/hbot/agent.py@{"vpcard_w": 120, "win_w": 1e16, "lr_w": 1e5}' \
  --bot 'obot=mnm/bots/obot/agent.py@{"open_mode": "lookahead", "open_score": "lin"}' \
  --bot 'vbot_rr3=mnm/bots/vbot/agent.py@{"weights": "vb_value_rr3.json"}' \
  --bot v4_mnm_tuned=mnm/bots/v4_mnm_tuned-divyaansh/agent.py \
  --bot "v4=mnm/agent/agent.py@$R11" \
  --bot 'v5=mnm/agent/agent.py@{"weights": "mnm_value_lvsb.json", "vs_f": {"look": true}}' \
  --bot 'v6n-dv=mnm/agent/agent.py@{"weights": "mnm_value_mix1.json"}'
