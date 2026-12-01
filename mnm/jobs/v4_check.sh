#!/bin/bash
# v4 = v3's settings (r2-11 weight scales) + obot's refitted opening. Package it and check it through
# the official script on v2/v3's 300 seeds (v2 0.763, v3 0.787).
cd ~/catan-agent-hackathon && source .venv/bin/activate
R11='{"gscale": {"vp": 2.409, "prod": 1.044, "build": 0.542, "dev": 0.991, "road": 1.379, "hand": 3.289}, "w": {"disc_me": -0.344}}'
python -m mnm.tools.build_submission --src mnm/agent --name v4 --weights mnm_value_lv2a.json --config "$R11"
python -m catan_kit.evaluate --a mnm/submit/v4/agent.py --b examples/f_agent.py --games 300 --seed0 600000
