#!/bin/bash
# vbot queue: rollout smoke test, then sets A and B, then the full rollout data. Never more than two
# heavy processes at once.
cd ~/catan-agent-hackathon && source .venv/bin/activate
until grep -q saved mnm/runs/vb_gen1.log; do sleep 10; done
echo "== rollout smoke test"
PYTHONHASHSEED=0 timeout 300 python mnm/bots/vbot/vb_roll.py --games 2 --q 0.3 --m 1 --workers 1 \
  --seed0 8000000 --out mnm/runs/vb_roll_smoke.npz 2>&1 | tail -3
echo "== set A"
bash mnm/bots/vbot/vb_jobA.sh
echo "== set B"
bash mnm/bots/vbot/vb_jobB.sh
echo "== rollouts"
PYTHONHASHSEED=0 python mnm/bots/vbot/vb_roll.py --games 500 --q 0.15 --m 3 --workers 2 \
  --out mnm/runs/vb_roll1.npz > mnm/runs/vb_roll1.log 2>&1
echo "== done"
