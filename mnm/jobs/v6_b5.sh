#!/bin/bash
# v6 batch 5: robustness. A candidate and v5's profile against the zoo (seed0 1290000, 400 games each).
# The group stage scores the mean over the worse half of the opponents, so look at the weakest rows.
# Usage: bash mnm/jobs/v6_b5.sh '<candidate params>' <tag>
cd ~/catan-agent-hackathon && source .venv/bin/activate
CAND=$1; TAG=$2
V5='{"weights": "mnm_value_lvsb.json"}'
R11='{"weights": "mnm_value_lv2a.json", "gscale": {"vp": 2.409, "prod": 1.044, "build": 0.542, "dev": 0.991, "road": 1.379, "hand": 3.289}, "w": {"disc_me": -0.344}}'
G="--games 400 --workers 8 --quiet --seed0 1290000"
opp() {  # tag path params
  for who in cand v5; do
    P=$CAND; [ $who = v5 ] && P=$V5
    [ $who = v5 ] && [ -f mnm/runs/v6b5_v5_$1.txt ] && { echo "[v5 vs $1] $(sed -n '3p' mnm/runs/v6b5_v5_$1.txt)"; continue; }
    N=$TAG; [ $who = v5 ] && N=v5
    python -m mnm.tools.arena --a mnm/agent/agent.py --a-params "$P" --b $2 ${3:+--b-params "$3"} $G \
      --log mnm/runs/v6b5_${N}_$1.jsonl > mnm/runs/v6b5_${N}_$1.txt
    echo "[$N vs $1] $(sed -n '3p' mnm/runs/v6b5_${N}_$1.txt)"
  done
}
opp realF examples/f_agent.py
opp rulebot submissions/v0-rulebot/agent.py
opp hbot mnm/bots/hbot/agent.py '{"vpcard_w": 120, "win_w": 1e16, "lr_w": 1e5}'
opp obot mnm/bots/obot/agent.py '{"open_mode": "lookahead", "open_score": "lin"}'
opp sbot3 mnm/bots/sbot/agent.py '{"depth": 3}'
opp v4 mnm/agent/agent.py "$R11"
opp lvsc mnm/agent/agent.py '{"weights": "mnm_value_lvsc.json"}'
opp rr3 mnm/agent/agent.py '{"weights": "mnm_value_rr3.json"}'
