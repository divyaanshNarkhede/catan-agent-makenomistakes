#!/bin/bash
# mbot vs fast F, paired with mbot_ctrl_ff: safer clock guard at gap 0.02 (look3) and gap 0.05 (look4).
cd ~/catan-agent-hackathon && source .venv/bin/activate
python -m mnm.tools.arena --a mnm/bots/mbot/agent.py --b mnm/bots/fastf/agent.py \
  --games 400 --workers 2 --log mnm/runs/mbot_look3_ff.jsonl --quiet | sed -n '3p' | sed 's/^/[look3] /'
python mnm/bots/mbot/mb_paired.py mnm/runs/mbot_ctrl_ff.jsonl mnm/runs/mbot_look3_ff.jsonl
python -m mnm.tools.summarize mnm/runs/mbot_look3_ff.jsonl | grep -A1 "A's clock" | tail -1
python -m mnm.tools.arena --a mnm/bots/mbot/agent.py --a-params '{"look_gap": 0.05}' --b mnm/bots/fastf/agent.py \
  --games 400 --workers 2 --log mnm/runs/mbot_look4_ff.jsonl --quiet | sed -n '3p' | sed 's/^/[look4] /'
python mnm/bots/mbot/mb_paired.py mnm/runs/mbot_ctrl_ff.jsonl mnm/runs/mbot_look4_ff.jsonl
python -m mnm.tools.summarize mnm/runs/mbot_look4_ff.jsonl | grep -A1 "A's clock" | tail -1
date
