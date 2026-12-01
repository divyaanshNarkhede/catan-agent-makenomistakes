#!/bin/bash
# mbot: control (lookahead off, must equal v2's 0.7375 on these games) and the default lookahead.
cd ~/catan-agent-hackathon && source .venv/bin/activate
python -m mnm.tools.arena --a mnm/bots/mbot/agent.py --a-params '{"look": false}' --b examples/f_agent.py \
  --games 400 --workers 2 --log mnm/runs/mbot_ctrl.jsonl --quiet | sed -n '3,5p' | sed 's/^/[ctrl] /'
python -m mnm.tools.arena --a mnm/bots/mbot/agent.py --b examples/f_agent.py \
  --games 400 --workers 2 --log mnm/runs/mbot_look1.jsonl --quiet | sed -n '3,5p' | sed 's/^/[look1] /'
python -m mnm.tools.summarize mnm/runs/mbot_look1.jsonl | grep -A1 "A's clock" | sed 's/^/[look1] /'
