#!/bin/bash
# Confirm lg83: real F on the second seed set (v2 = 0.738 there), and head-to-head against v2.
cd ~/catan-agent-hackathon && source .venv/bin/activate
P='{"weights": "vb_value_lg83.json"}'
python -m mnm.tools.arena --a mnm/bots/vbot/agent.py --a-params "$P" --b examples/f_agent.py \
  --games 400 --seed0 500000 --workers 2 --log mnm/runs/vbot_lg83_realF_500k.jsonl --quiet \
  | sed -n '3,5p' | sed 's/^/[lg83 vs real F, 500000] /'
python -m mnm.tools.arena --a mnm/bots/vbot/agent.py --a-params "$P" --b mnm/agent/agent.py \
  --games 400 --seed0 990000 --workers 2 --log mnm/runs/vbot_lg83_vs_v2.jsonl --quiet \
  | sed -n '3,5p' | sed 's/^/[lg83 vs v2, 990000] /'
python -m mnm.tools.summarize mnm/runs/vbot_lg83_realF_500k.jsonl | grep -E "clock|CPU per game"
