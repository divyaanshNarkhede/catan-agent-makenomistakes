#!/bin/bash
# v6 data round 1 (14:10 IST): policy iteration on the 50/50 lvsb+rr3 mix (MIX).
# (a) MIX-vs-MIX self-play outcome data (83 features), (b) rollout-labelled successors with MIX as the
# rollout policy against a pool with MIX itself, fast F, lvsb, rr3 and rulebot (mnm/tools/roll.py).
cd ~/catan-agent-hackathon && source .venv/bin/activate
while pgrep -f v6_b2.sh > /dev/null; do sleep 5; done
MIX='{"mix": [["mnm_value_lvsb.json", 0.5], ["mnm_value_rr3.json", 0.5]]}'
PYTHONHASHSEED=0 python -m mnm.tools.gen_data --agent mnm/agent/agent.py --params "$MIX" \
  --opp mnm/agent/agent.py --opp-params "$MIX" --games 6000 --p 0.15 --seed0 2100000 --workers 3 \
  --out mnm/runs/data_selfmix.npz > mnm/runs/gen_selfmix.log 2>&1 &
PYTHONHASHSEED=0 python mnm/tools/roll.py --games 1200 --q 0.15 --m 3 --params "$MIX" --workers 5 \
  --seed0 8500000 --out mnm/runs/roll_m1.npz > mnm/runs/roll_m1.log 2>&1 &
wait
tail -1 mnm/runs/gen_selfmix.log mnm/runs/roll_m1.log
