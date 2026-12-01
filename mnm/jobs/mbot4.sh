#!/bin/bash
# mbot vs fast F, paired with mbot_ctrl_ff: gap 0.01 (look5); gap 0.02 with 2 candidates (look6).
cd ~/catan-agent-hackathon && source .venv/bin/activate
python -m mnm.tools.arena --a mnm/bots/mbot/agent.py --a-params '{"look_gap": 0.01}' --b mnm/bots/fastf/agent.py \
  --games 400 --workers 2 --log mnm/runs/mbot_look5_ff.jsonl --quiet | sed -n '3p' | sed 's/^/[look5] /'
python mnm/bots/mbot/mb_paired.py mnm/runs/mbot_ctrl_ff.jsonl mnm/runs/mbot_look5_ff.jsonl
python -m mnm.tools.summarize mnm/runs/mbot_look5_ff.jsonl | grep -A1 "A's clock" | tail -1
python -m mnm.tools.arena --a mnm/bots/mbot/agent.py --a-params '{"look_k": 2}' --b mnm/bots/fastf/agent.py \
  --games 400 --workers 2 --log mnm/runs/mbot_look6_ff.jsonl --quiet | sed -n '3p' | sed 's/^/[look6] /'
python mnm/bots/mbot/mb_paired.py mnm/runs/mbot_ctrl_ff.jsonl mnm/runs/mbot_look6_ff.jsonl
python -m mnm.tools.summarize mnm/runs/mbot_look6_ff.jsonl | grep -A1 "A's clock" | tail -1
date
