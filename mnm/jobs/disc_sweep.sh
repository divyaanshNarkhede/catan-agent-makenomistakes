#!/bin/bash
# LV2a with a hand-set end-of-turn discard penalty (logit per expected discarded card).
cd ~/catan-agent-hackathon && source .venv/bin/activate
for w in -0.1 -0.25; do
  python -m mnm.tools.arena --a mnm/agent/agent.py \
    --a-params "{\"weights\": \"mnm_value_lv2a.json\", \"w\": {\"disc_me\": $w}}" \
    --b examples/f_agent.py --games 400 --workers 2 --log mnm/runs/lv2a_disc$w.jsonl --quiet \
    | head -22 | sed "s/^/[disc $w] /"
done
