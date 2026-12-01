#!/bin/bash
# vbot queue 3: confirm r03 on fresh boards; second rollout set; ranking fits with beta 3 and 10.
cd ~/catan-agent-hackathon && source .venv/bin/activate
O=mnm/bots/vbot
L1=mnm/runs/vb_league1.npz
L2=mnm/runs/vb_league2.npz
play() {   # name weights opponent-path opponent-tag seed0
  python -m mnm.tools.arena --a $O/agent.py --a-params "{\"weights\": \"$2\"}" --b $3 \
    --games 400 --seed0 $5 --workers 2 --log mnm/runs/vbot_$1_$4_$5.jsonl --quiet \
    | sed -n '3,3p' | sed "s/^/[$1 vs $4, $5] /"
}
echo "== confirm r03"
play r03 vb_value_r03.json examples/f_agent.py realF 500000
play r03 vb_value_r03.json mnm/agent/agent.py v2 500000
echo "== rollouts 2"
PYTHONHASHSEED=0 python $O/vb_roll.py --games 600 --q 0.15 --m 3 --workers 2 --seed0 8300000 \
  --out mnm/runs/vb_roll2.npz > mnm/runs/vb_roll2.log 2>&1
tail -1 mnm/runs/vb_roll2.log
echo "== ranking fits on both rollout sets"
for b in 3 10; do
  python $O/vb_train_roll.py --mc $L1 $L2 --roll mnm/runs/vb_roll1.npz mnm/runs/vb_roll2.npz \
    --nfeat 83 --alpha 0 --beta $b --out $O/vb_value_rr$b.json | grep -E "alpha|outcome" &
done
wait
for b in 3 10; do
  play rr$b vb_value_rr$b.json mnm/bots/fastf/agent.py fastf 990000
  play rr$b vb_value_rr$b.json mnm/agent/agent.py v2 990000
  play rr$b vb_value_rr$b.json mnm/agent/agent.py v2 500000
done
echo "== done"; date
