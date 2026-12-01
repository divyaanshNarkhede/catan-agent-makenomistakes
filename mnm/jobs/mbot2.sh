#!/bin/bash
# mbot vs fast F, paired: control (lookahead off) and lookahead with dev-card leaf averaging + CRN.
cd ~/catan-agent-hackathon && source .venv/bin/activate
python -m mnm.tools.arena --a mnm/bots/mbot/agent.py --a-params '{"look": false}' --b mnm/bots/fastf/agent.py \
  --games 400 --workers 2 --log mnm/runs/mbot_ctrl_ff.jsonl --quiet | sed -n '3p' | sed 's/^/[ctrl] /'
python -m mnm.tools.arena --a mnm/bots/mbot/agent.py --b mnm/bots/fastf/agent.py \
  --games 400 --workers 2 --log mnm/runs/mbot_look2_ff.jsonl --quiet | sed -n '3p' | sed 's/^/[look2] /'
python mnm/bots/mbot/mb_paired.py mnm/runs/mbot_ctrl_ff.jsonl mnm/runs/mbot_look2_ff.jsonl
python -m mnm.tools.summarize mnm/runs/mbot_look2_ff.jsonl | grep -A1 "A's clock" | tail -1
date
