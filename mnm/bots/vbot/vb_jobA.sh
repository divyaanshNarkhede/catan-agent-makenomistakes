#!/bin/bash
# vbot set A, on the F-vs-F data (74 features): regularisation and collinearity, each played in v2's
# full setup vs fast F on seed0 990000 (v2 = 295/400 = 0.738 on these games).
cd ~/catan-agent-hackathon && source .venv/bin/activate
until grep -q saved mnm/runs/vb_gen1.log; do sleep 10; done
D=mnm/runs/data_f2.npz
T=mnm/bots/vbot/vb_train.py
O=mnm/bots/vbot
python $T $D --C 1e-4 --out $O/vb_value_c4.json > mnm/runs/vb_tr_c4.log 2>&1 &
python $T $D --C 1e-5 --out $O/vb_value_c5.json > mnm/runs/vb_tr_c5.log 2>&1 &
wait
python $T $D --drop sett_me,city_me,sett_op,city_op,road_me,road_op,army_me,army_op \
  --out $O/vb_value_nocol.json > mnm/runs/vb_tr_nocol.log 2>&1 &
python $T $D --l1 --C 2e-4 --out $O/vb_value_l1.json > mnm/runs/vb_tr_l1.log 2>&1 &
wait
for v in c4 c5 nocol l1; do grep -h "val log-loss" mnm/runs/vb_tr_$v.log | sed "s/^/[$v fit] /"; done
play() {
  python -m mnm.tools.arena --a mnm/bots/vbot/agent.py --a-params "{\"weights\": \"vb_value_$1.json\"}" \
    --b mnm/bots/fastf/agent.py --games 400 --workers 2 --log mnm/runs/vbot_$1.jsonl --quiet \
    | sed -n '3,5p' | sed "s/^/[$1] /"
}
for v in c4 c5 nocol l1; do play $v; done
