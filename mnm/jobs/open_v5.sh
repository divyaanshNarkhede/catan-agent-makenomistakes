#!/bin/bash
# Opening data with v5's general play (lvsb value, no F lookahead) as the middle game, then refit.
cd ~/catan-agent-hackathon && source .venv/bin/activate
rm -rf mnm/runs/genv5 && cp -r mnm/submit/v5 mnm/runs/genv5 && echo '{}' > mnm/runs/genv5/mnm_config.json
PYTHONPATH=. PYTHONHASHSEED=0 python mnm/bots/obot/ob_gen_v2.py --games 12000 --workers 3 \
  --seed0 12000000 --v2 mnm/runs/genv5/agent.py --weights ob_open_weights_v2a.json \
  --out mnm/runs/ob_open_v5.npz
PYTHONPATH=. PYTHONHASHSEED=0 python mnm/bots/obot/ob_train.py mnm/runs/ob_open_v5.npz --asym \
  --out mnm/agent/mnm_open_weights_v5a.json
PYTHONPATH=. PYTHONHASHSEED=0 python mnm/bots/obot/ob_train.py mnm/runs/ob_open_v2a.npz mnm/runs/ob_open_v5.npz --asym \
  --out mnm/agent/mnm_open_weights_v5b.json
