#!/bin/bash
# v1 (learned value) with and without obot's snake-draft opening (learned "lin" score), paired seeds.
cd ~/catan-agent-hackathon && source .venv/bin/activate
OPEN='{"opening": {"open_mode": "lookahead", "open_score": "lin"}}'
for s in 990000 500000; do
  python -m mnm.tools.arena --a mnm/agent/agent.py --a-params "$OPEN" --b examples/f_agent.py \
    --games 400 --seed0 $s --workers 2 --log mnm/runs/v1open_s$s.jsonl --quiet | head -5 | sed "s/^/[v1+open $s] /"
done
python -m mnm.tools.arena --a mnm/agent/agent.py --b examples/f_agent.py \
  --games 400 --seed0 500000 --workers 2 --log mnm/runs/v1_s500000.jsonl --quiet | head -5 | sed "s/^/[v1 500000] /"
python -m mnm.tools.summarize mnm/runs/v1open_s990000.jsonl | grep -A3 "^opening"
