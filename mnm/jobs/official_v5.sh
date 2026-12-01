#!/bin/bash
# v5 package: self-play value lvsb, refitted opening, F-only lookahead. Official script, v2-v4's seeds.
cd ~/catan-agent-hackathon && source .venv/bin/activate
python -m mnm.tools.build_submission --src mnm/agent --name v5 --weights mnm_value_lvsb.json \
  --config '{"vs_f": {"look": true}}'
python -m catan_kit.evaluate --a mnm/submit/v5/agent.py --b examples/f_agent.py --games 300 --seed0 600000
