#!/bin/bash
# Overfitting check: one agent (seat A, under the harness clock) against 27 opponents, many built
# unlike ours. Opponents play OFF the clock (mnm.tools.arena_free), so search bots play at full
# strength. Fresh boards seed0 2000000 and dice key "zoo-divyaansh" (never used before).
# Usage: [ONLY="opp ..."] bash mnm/jobs/zoo_test-divyaansh.sh <tag> '<A params>' <rulebot path> <workers> <python>
cd "$(dirname "$0")/../.."
TAG=$1; P=$2; RULEBOT=$3; W=$4; PY=$5
OUT=mnm/runs/zoo_$TAG-divyaansh.tsv
[ -z "$ONLY" ] && : > $OUT   # ONLY="name ..." reruns some opponents, appending
Z=mnm/bots/zoo-divyaansh/agent.py
R11='{"weights": "mnm_value_lv2a.json", "gscale": {"vp": 2.409, "prod": 1.044, "build": 0.542, "dev": 0.991, "road": 1.379, "hand": 3.289}, "w": {"disc_me": -0.344}}'
O7='{"open_mode": "lookahead", "open_score": "lin", "open_road": "f", "open_weights": "mnm_open_weights_v7b-divyaansh.json"}'
opp() {  # group name games path [params]
  [ -n "$ONLY" ] && [[ " $ONLY " != *" $2 "* ]] && return
  f=mnm/runs/zoo_${TAG}_vs_$2-divyaansh
  PYTHONHASHSEED=0 $PY -m mnm.tools.arena_free --a mnm/agent/agent.py --a-params "$P" --b $4 ${5:+--b-params "$5"} \
    --games $3 --seed0 2000000 --key zoo-divyaansh --workers $W --quiet --log $f.jsonl > $f.txt 2>&1
  w=$(sed -n '3p' $f.txt | sed -E 's/.*win rate ([0-9.]+).*\(([0-9]+) W.*/\1\t\2/')
  first=$(grep "sitting first" $f.txt | sed -E 's/.*: ([0-9.]+) over.*/\1/')
  second=$(grep "sitting second" $f.txt | sed -E 's/.*: ([0-9.]+) over.*/\1/')
  cpu=$(grep -A1 "^A's clock" $f.txt | tail -1 | sed -E 's/.*mean ([0-9]+) ms, worst ([0-9]+) ms.*over clock ([0-9]+);  errors ([0-9]+).*/\1\t\2\t\3\t\4/')
  berr=$(grep "^B's clock" $f.txt | sed -E 's/.*errors ([0-9]+).*/\1/')
  echo -e "$1\t$2\t$3\t$w\t$first\t$second\t$cpu\t$berr" | tee -a $OUT
}
# group A: built unlike our agents (catanatron's own players)
opp other random 400 $Z '{"kind": "random"}'
opp other weighted_random 400 $Z '{"kind": "weighted_random"}'
opp other vp_greedy 400 $Z '{"kind": "vp"}'
opp other alphabeta2 400 $Z '{"kind": "alphabeta", "depth": 2}'
opp other sameturn_ab2 400 $Z '{"kind": "sameturn_alphabeta", "depth": 2}'
opp other alphabeta3p 200 $Z '{"kind": "alphabeta", "depth": 3, "prunning": true}'
opp other mcts25 200 $Z '{"kind": "mcts", "sims": 25}'
# group B: F and F with other weights / noise
opp F F 400 $Z '{"kind": "value"}'
opp F F_contender 400 $Z '{"kind": "value", "contender": true}'
opp F F_eps15 400 $Z '{"kind": "value", "epsilon": 0.15}'
opp F F_road 400 $Z '{"kind": "value", "scale": {"longest_road": 1000}}'
opp F F_army 400 $Z '{"kind": "value", "scale": {"hand_devs": 1000, "army_size": 1000}}'
opp F F_noblock 400 $Z '{"kind": "value", "scale": {"enemy_production": 0}}'
opp F F_hoard 400 $Z '{"kind": "value", "scale": {"discard_penalty": 0, "hand_resources": 10000}}'
# group C: teammates' and forks' bots
opp team rulebot 400 $RULEBOT
opp team hbot 400 mnm/bots/hbot/agent.py '{"vpcard_w": 120, "win_w": 1e16, "lr_w": 1e5}'
opp team obot 400 mnm/bots/obot/agent.py '{"open_mode": "lookahead", "open_score": "lin"}'
opp team sbot3 200 mnm/bots/sbot/agent.py '{"depth": 3}'
opp team mbot 200 mnm/bots/mbot/agent.py
opp team vbot_lg83 400 mnm/bots/vbot/agent.py '{"weights": "vb_value_lg83.json"}'
opp team vbot_rr3 400 mnm/bots/vbot/agent.py '{"weights": "vb_value_rr3.json"}'
opp team v4_mnm_tuned 400 mnm/bots/v4_mnm_tuned-divyaansh/agent.py
# group D: our own line
opp ours v1 400 mnm/agent/agent.py '{"weights": "mnm_value_lv2a.json", "opening": null}'
opp ours v4 400 mnm/agent/agent.py "$R11"
opp ours v5 400 mnm/agent/agent.py '{"weights": "mnm_value_lvsb.json", "vs_f": {"look": true}}'
opp ours v6n 400 mnm/agent/agent.py '{"weights": "mnm_value_mix1.json"}'
opp ours v7 400 mnm/agent/agent.py "{\"weights\": \"mnm_value_mix1.json\", \"opening\": $O7}"
