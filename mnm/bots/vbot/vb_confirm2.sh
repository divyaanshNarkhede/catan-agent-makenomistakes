#!/bin/bash
# Confirm rr3: real F on seed0 500000 (v2: 295/400) and a third head-to-head set vs v2.
cd ~/catan-agent-hackathon && source .venv/bin/activate
P='{"weights": "vb_value_rr3.json"}'
python -m mnm.tools.arena --a mnm/bots/vbot/agent.py --a-params "$P" --b examples/f_agent.py \
  --games 400 --seed0 500000 --workers 2 --log mnm/runs/vbot_rr3_realF_500000.jsonl --quiet \
  | sed -n '3,5p' | sed 's/^/[rr3 vs real F, 500000] /'
python -m mnm.tools.arena --a mnm/bots/vbot/agent.py --a-params "$P" --b mnm/agent/agent.py \
  --games 400 --seed0 300000 --workers 2 --log mnm/runs/vbot_rr3_v2_300000.jsonl --quiet \
  | sed -n '3,3p' | sed 's/^/[rr3 vs v2, 300000] /'
python -m mnm.tools.summarize mnm/runs/vbot_rr3_realF_500000.jsonl | grep -E "CPU per game"
