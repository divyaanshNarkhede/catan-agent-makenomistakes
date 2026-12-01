#!/bin/bash
# v7 opening refit away from F (14:30 IST). The opening score (mnm_open_weights_v2a) was fitted on
# games against fast F, and v5a too. Here the explored seat plays v6n-divyaansh's middle game
# (MIX value, no lookahead) against (A) v6n-divyaansh itself and (B) v0-rulebot, a rule bot with
# another style. Fits: asymmetric on A+B (v7a) and on A only (v7s).
cd ~/catan-agent-hackathon && source .venv/bin/activate
G=mnm/runs/genv6n-divyaansh
rm -rf $G && cp -r mnm/submit/v6n-divyaansh $G
PYTHONPATH=. PYTHONHASHSEED=0 python mnm/bots/obot/ob_gen_v2.py --games 9000 --workers 4 \
  --seed0 13000000 --v2 $G/agent.py --opp $G/agent.py --weights ob_open_weights_v2a.json \
  --out mnm/runs/ob_open_self-divyaansh.npz > mnm/runs/ob_open_self-divyaansh.log 2>&1 &
PYTHONPATH=. PYTHONHASHSEED=0 python mnm/bots/obot/ob_gen_v2.py --games 5000 --workers 2 \
  --seed0 13500000 --v2 $G/agent.py --opp submissions/v0-rulebot/agent.py --weights ob_open_weights_v2a.json \
  --out mnm/runs/ob_open_rulebot-divyaansh.npz > mnm/runs/ob_open_rulebot-divyaansh.log 2>&1 &
wait
tail -n2 mnm/runs/ob_open_self-divyaansh.log mnm/runs/ob_open_rulebot-divyaansh.log
PYTHONPATH=. PYTHONHASHSEED=0 python mnm/bots/obot/ob_train.py mnm/runs/ob_open_self-divyaansh.npz \
  mnm/runs/ob_open_rulebot-divyaansh.npz --asym --out mnm/agent/mnm_open_weights_v7a-divyaansh.json | tail -6
PYTHONPATH=. PYTHONHASHSEED=0 python mnm/bots/obot/ob_train.py mnm/runs/ob_open_self-divyaansh.npz \
  --asym --out mnm/agent/mnm_open_weights_v7s-divyaansh.json | tail -6
