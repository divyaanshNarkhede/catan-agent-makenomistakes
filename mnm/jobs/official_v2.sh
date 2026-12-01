#!/bin/bash
# Build submission v2 (v1 + obot opening) and play it through the official scoring script.
cd ~/catan-agent-hackathon && source .venv/bin/activate
python -m mnm.tools.build_submission --src mnm/agent --name v2 --weights mnm_value_lv2a.json
python -m catan_kit.evaluate --a mnm/submit/v2/agent.py --b examples/f_agent.py --games 300 --seed0 600000
