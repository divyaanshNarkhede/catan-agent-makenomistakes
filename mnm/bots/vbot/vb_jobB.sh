#!/bin/bash
# vbot set B, league data (games among F, v2, hbot, sbot3, obot, rulebot and mirrors).
#   lg74:   league only, the main agent's 74 features      -> effect of the data
#   f2lg74: F-vs-F + league, 74 features                    -> pooled data
#   lg83:   league only, plus vbot's 9 extra features       -> effect of the features (vs lg74)
cd ~/catan-agent-hackathon && source .venv/bin/activate
until grep -q saved mnm/runs/vb_gen1.log; do sleep 10; done
D=mnm/runs/data_f2.npz
L=mnm/runs/vb_league1.npz
T=mnm/bots/vbot/vb_train.py
O=mnm/bots/vbot
python $T $L --nfeat 74 --out $O/vb_value_lg74.json > mnm/runs/vb_tr_lg74.log 2>&1 &
python $T $D $L --nfeat 74 --out $O/vb_value_f2lg74.json > mnm/runs/vb_tr_f2lg74.log 2>&1 &
wait
python $T $L --nfeat 83 --out $O/vb_value_lg83.json > mnm/runs/vb_tr_lg83.log 2>&1
for v in lg74 f2lg74 lg83; do grep -h "val log-loss" mnm/runs/vb_tr_$v.log | sed "s/^/[$v fit] /"; done
play() {
  python -m mnm.tools.arena --a mnm/bots/vbot/agent.py --a-params "{\"weights\": \"vb_value_$1.json\"}" \
    --b mnm/bots/fastf/agent.py --games 400 --workers 2 --log mnm/runs/vbot_$1.jsonl --quiet \
    | sed -n '3,5p' | sed "s/^/[$1] /"
}
for v in lg74 f2lg74 lg83; do play $v; done
