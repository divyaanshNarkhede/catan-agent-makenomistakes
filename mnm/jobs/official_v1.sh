#!/bin/bash
# Build submission v1 and play it through the official scoring script (real harness, real clock).
cd ~/catan-agent-hackathon && source .venv/bin/activate
python -m mnm.tools.build_submission --src mnm/agent --name v1 --weights mnm_value_lv2a.json
python -m catan_kit.evaluate --a mnm/submit/v1/agent.py --b examples/f_agent.py --games 200
