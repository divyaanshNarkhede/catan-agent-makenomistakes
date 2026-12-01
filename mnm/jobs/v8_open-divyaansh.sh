#!/bin/bash
# v8 opening data, round 2 (15:00 IST): the explored seat plays v7-divyaansh's middle game (MIX value,
# v7b opening as its own pick) against a broad field: v7 itself, the v5 package, vbot (rr3), rulebot
# and fast F. Then an asymmetric refit pooled with v7b's 30k games -> mnm_open_weights_v8o-divyaansh.
cd ~/catan-agent-hackathon && source .venv/bin/activate
G=mnm/runs/genv7-divyaansh
rm -rf $G && cp -r mnm/submit/v7-divyaansh $G
W=$PWD/mnm/agent/mnm_open_weights_v7b-divyaansh.json
gen() {  # tag opponent games workers seed0
  PYTHONPATH=. PYTHONHASHSEED=0 python mnm/bots/obot/ob_gen_v2.py --games $3 --workers $4 --seed0 $5 \
    --v2 $G/agent.py --opp $2 --weights $W --out mnm/runs/ob_open8_$1-divyaansh.npz \
    > mnm/runs/ob_open8_$1-divyaansh.log 2>&1
}
gen self $G/agent.py 5000 2 14000000 &
gen v5 mnm/submit/v5/agent.py 2500 2 14100000 &
gen vbot mnm/bots/vbot/agent.py 2500 1 14200000 &
gen rulebot submissions/v0-rulebot/agent.py 2500 1 14300000 &
gen fastf mnm/bots/fastf/agent.py 2500 1 14400000 &
wait
tail -qn1 mnm/runs/ob_open8_*-divyaansh.log
R=mnm/runs
PYTHONPATH=. PYTHONHASHSEED=0 python mnm/bots/obot/ob_train.py $R/ob_open_v2a.npz $R/ob_open_self-divyaansh.npz \
  $R/ob_open_rulebot-divyaansh.npz $R/ob_open8_self-divyaansh.npz $R/ob_open8_v5-divyaansh.npz \
  $R/ob_open8_vbot-divyaansh.npz $R/ob_open8_rulebot-divyaansh.npz $R/ob_open8_fastf-divyaansh.npz \
  --asym --out mnm/agent/mnm_open_weights_v8o-divyaansh.json 2>&1 | grep -E -i "games|log-loss|wrote"
PYTHONPATH=. PYTHONHASHSEED=0 python mnm/bots/obot/ob_train.py $R/ob_open_self-divyaansh.npz \
  $R/ob_open_rulebot-divyaansh.npz $R/ob_open8_self-divyaansh.npz $R/ob_open8_v5-divyaansh.npz \
  $R/ob_open8_vbot-divyaansh.npz $R/ob_open8_rulebot-divyaansh.npz $R/ob_open8_fastf-divyaansh.npz \
  --asym --out mnm/agent/mnm_open_weights_v8n-divyaansh.json 2>&1 | grep -E -i "games|log-loss|wrote"
