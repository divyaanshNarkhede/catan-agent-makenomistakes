#!/bin/bash
# League evolution, race 1: v2 and 15 mutants (feature-group weight scales, discard weight) fight a
# pool of six bots by successive halving. Candidate 0 is v2 itself, the control.
cd ~/catan-agent-hackathon && source .venv/bin/activate
python -m mnm.tools.race --cands 16 --rounds 4 --games0 60 --workers 2 --seed 1 --out mnm/runs/race1.json \
  --pool F=examples/f_agent.py \
  --pool v2=mnm/agent/agent.py \
  --pool 'hbot=mnm/bots/hbot/agent.py@{"vpcard_w": 120, "win_w": 1e16, "lr_w": 1e5}' \
  --pool 'sbot3=mnm/bots/sbot/agent.py@{"depth": 3}' \
  --pool 'obot=mnm/bots/obot/agent.py@{"open_mode": "lookahead", "open_score": "lin"}' \
  --pool rulebot=submissions/v0-rulebot/agent.py
