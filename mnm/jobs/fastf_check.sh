#!/bin/bash
# Is fast F a faithful stand-in for F? fastF vs F should be ~0.5, and v2 vs fastF should match
# v2 vs F (0.738 on seeds 990000).
cd ~/catan-agent-hackathon && source .venv/bin/activate
python -m mnm.tools.arena --a mnm/bots/fastf/agent.py --b examples/f_agent.py --games 400 --workers 2 \
  --log mnm/runs/fastf_vs_f.jsonl --quiet | sed -n '3,5p;/clock/,+1p' | sed 's/^/[fastF vs F] /'
python -m mnm.tools.arena --a mnm/agent/agent.py --b mnm/bots/fastf/agent.py --games 400 --workers 2 \
  --log mnm/runs/v2_vs_fastf.jsonl --quiet | sed -n '3,5p;/clock/,+1p' | sed 's/^/[v2 vs fastF] /'
