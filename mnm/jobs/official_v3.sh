#!/bin/bash
# v3 = v2 code with race 2's winner (r2-11) baked in as the package's config. Official script check.
cd ~/catan-agent-hackathon && source .venv/bin/activate
R11='{"gscale": {"vp": 2.409, "prod": 1.044, "build": 0.542, "dev": 0.991, "road": 1.379, "hand": 3.289}, "w": {"disc_me": -0.344}}'
python -m mnm.tools.build_submission --src mnm/agent --name v3 --weights mnm_value_lv2a.json --config "$R11"
cat mnm/submit/v3/mnm_config.json; echo
python -m catan_kit.evaluate --a mnm/submit/v3/agent.py --b examples/f_agent.py --games 300 --seed0 600000
