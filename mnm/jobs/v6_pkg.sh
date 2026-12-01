#!/bin/bash
# Build a v6 package and run the pre-upload gates. Usage: bash mnm/jobs/v6_pkg.sh <name> <weights-file> [config-json]
#  1. build (mnm/submit/<name>, .zip), config: F-only lookahead, detector decides after game 1's opening
#  2. official catan_kit.evaluate vs F, seed0 600000, 300 games (v2 0.763, v5 0.827 on these games)
#  3. held-out: seed0 7100000 + held-out dice key, 800 games, vs real F (chunk 100 and chunk 4) and
#     head-to-head vs the v5 package (v6 loads first so both use the 83-feature core; lvsb uses
#     its 74-feature prefix, identical values)
cd ~/catan-agent-hackathon && source .venv/bin/activate
DEF='{"vs_f": {"look": true}, "oppid_min_checks": 2}'
N=$1; W=$2; CFG=${3:-$DEF}
python -m mnm.tools.build_submission --src mnm/agent --name $N --weights $W \
  --config "$CFG"
python -m catan_kit.evaluate --a mnm/submit/$N/agent.py --b examples/f_agent.py --games 300 --seed0 600000 \
  > mnm/runs/official_$N.log 2>&1
tail -15 mnm/runs/official_$N.log
K="heldout-key-not-used-for-tuning"
A="--games 800 --seed0 7100000 --key $K --workers 8 --quiet"
for c in 100 4; do
  python -m mnm.tools.arena --a mnm/submit/$N/agent.py --b examples/f_agent.py $A --chunk $c \
    --log mnm/runs/heldout_${N}_vs_f_c$c.jsonl > mnm/runs/heldout_${N}_vs_f_c$c.txt
  echo "[$N vs F, held-out, chunk $c] $(sed -n '3p' mnm/runs/heldout_${N}_vs_f_c$c.txt) | $(grep -A1 "^A's clock" mnm/runs/heldout_${N}_vs_f_c$c.txt | tail -1)"
done
python -m mnm.tools.arena --a mnm/submit/$N/agent.py --b mnm/submit/v5/agent.py $A --chunk 100 \
  --log mnm/runs/heldout_${N}_vs_v5.jsonl > mnm/runs/heldout_${N}_vs_v5.txt
echo "[$N vs v5, held-out] $(sed -n '3p' mnm/runs/heldout_${N}_vs_v5.txt)"
python -m mnm.tools.arena --a mnm/submit/$N/agent.py --b submissions/v0-rulebot/agent.py $A --chunk 100 \
  --log mnm/runs/heldout_${N}_vs_rulebot.jsonl > mnm/runs/heldout_${N}_vs_rulebot.txt
echo "[$N vs rulebot, held-out] $(sed -n '3p' mnm/runs/heldout_${N}_vs_rulebot.txt) (v5 0.674)"
