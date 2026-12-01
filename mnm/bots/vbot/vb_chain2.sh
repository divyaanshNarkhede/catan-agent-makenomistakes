#!/bin/bash
# vbot queue 2: more league data -> lg83b; rollouts -> ranking-loss fits. Two heavy processes at most.
cd ~/catan-agent-hackathon && source .venv/bin/activate
O=mnm/bots/vbot
L1=mnm/runs/vb_league1.npz
L2=mnm/runs/vb_league2.npz
play() {   # name weights-file opponent-path opponent-tag
  python -m mnm.tools.arena --a $O/agent.py --a-params "{\"weights\": \"$2\"}" --b $3 \
    --games 400 --seed0 990000 --workers 2 --log mnm/runs/vbot_$1_$4.jsonl --quiet \
    | sed -n '3,3p' | sed "s/^/[$1 vs $4] /"
}
until grep -q saved mnm/runs/vb_gen2.log; do sleep 10; done
echo "== lg83b"
python $O/vb_train.py $L1 $L2 --nfeat 83 --out $O/vb_value_lg83b.json | grep "val log-loss"
play lg83b vb_value_lg83b.json mnm/bots/fastf/agent.py fastf
play lg83b vb_value_lg83b.json mnm/agent/agent.py v2
echo "== rollouts"
PYTHONHASHSEED=0 python $O/vb_roll.py --games 400 --q 0.15 --m 3 --workers 2 \
  --out mnm/runs/vb_roll1.npz > mnm/runs/vb_roll1.log 2>&1
tail -1 mnm/runs/vb_roll1.log
echo "== ranking fits"
python $O/vb_train_roll.py --mc $L1 $L2 --roll mnm/runs/vb_roll1.npz --nfeat 83 --alpha 1 --beta 1 \
  --out $O/vb_value_r11.json &
python $O/vb_train_roll.py --mc $L1 $L2 --roll mnm/runs/vb_roll1.npz --nfeat 83 --alpha 0 --beta 3 \
  --out $O/vb_value_r03.json &
wait
for v in r11 r03; do
  play $v vb_value_$v.json mnm/bots/fastf/agent.py fastf
  play $v vb_value_$v.json mnm/agent/agent.py v2
done
echo "== done"; date
