#!/bin/bash
# mbot defaults (gap 0.02, k 3): real F on seeds 500000 (paired with v2's v1open_s500000 = 0.738),
# and head-to-head against the frozen v2 submission on seeds 990000.
cd ~/catan-agent-hackathon && source .venv/bin/activate
python -m mnm.tools.arena --a mnm/bots/mbot/agent.py --b examples/f_agent.py --seed0 500000 \
  --games 400 --workers 2 --log mnm/runs/mbot_look3_F500.jsonl --quiet | sed -n '3,5p' | sed 's/^/[vsF 500000] /'
python mnm/bots/mbot/mb_paired.py mnm/runs/v1open_s500000.jsonl mnm/runs/mbot_look3_F500.jsonl
python -m mnm.tools.summarize mnm/runs/mbot_look3_F500.jsonl | grep -A1 "A's clock" | tail -1
python -m mnm.tools.arena --a mnm/bots/mbot/agent.py --b mnm/submit/v2/agent.py \
  --games 400 --workers 2 --log mnm/runs/mbot_look3_vs_v2.jsonl --quiet | sed -n '3,5p' | sed 's/^/[vs v2] /'
python -m mnm.tools.summarize mnm/runs/mbot_look3_vs_v2.jsonl | grep -A1 "A's clock" | tail -1
date
