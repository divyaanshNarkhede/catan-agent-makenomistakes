#!/bin/bash
# Laptop copy of v7_league-divyaansh.sh (+ v7 as a 12th opponent). v7 selection by league, as the group stage scores it (mean win rate over the worse half of the
# opponents), not by F. A candidate (dev agent + params) plays 400 games against each of 11 bots,
# seed0 1400000 (fresh). Usage: bash mnm/jobs/v7_league-divyaansh.sh <tag> '<params>'
# Prints each row, then mean, worst-half mean (6 worst of 11) and the mean without F.
cd "$(dirname "$0")/../.."
TAG=$1; P=$2
G="--games 400 --workers 14 --quiet --seed0 1400000"
R11='{"weights": "mnm_value_lv2a.json", "gscale": {"vp": 2.409, "prod": 1.044, "build": 0.542, "dev": 0.991, "road": 1.379, "hand": 3.289}, "w": {"disc_me": -0.344}}'
OUT=mnm/runs/league_$TAG-divyaansh.tsv
: > $OUT
opp() {  # name path [params]
  f=mnm/runs/league_${TAG}_vs_$1-divyaansh
  PYTHONHASHSEED=0 .venv/bin/python -m mnm.tools.arena --a mnm/agent/agent.py --a-params "$P" --b $2 ${3:+--b-params "$3"} $G \
    --log $f.jsonl > $f.txt
  w=$(sed -n '3p' $f.txt | sed -E 's/.*win rate ([0-9.]+).*/\1/')
  echo -e "$1\t$w" | tee -a $OUT
}
opp realF examples/f_agent.py
opp rulebot submissions/v0-rulebot/agent.py
opp hbot mnm/bots/hbot/agent.py '{"vpcard_w": 120, "win_w": 1e16, "lr_w": 1e5}'
opp obot mnm/bots/obot/agent.py '{"open_mode": "lookahead", "open_score": "lin"}'
opp sbot3 mnm/bots/sbot/agent.py '{"depth": 3}'
opp v4tn mnm/bots/v4_mnm_tuned-divyaansh/agent.py
opp v4 mnm/agent/agent.py "$R11"
opp lvsc mnm/agent/agent.py '{"weights": "mnm_value_lvsc.json"}'
opp rr3 mnm/agent/agent.py '{"weights": "mnm_value_rr3.json"}'
opp v5 mnm/agent/agent.py '{"weights": "mnm_value_lvsb.json"}'
opp v6n mnm/agent/agent.py '{"weights": "mnm_value_mix1.json"}'
opp v7 mnm/agent/agent.py '{"weights": "mnm_value_mix1.json", "opening": {"open_mode": "lookahead", "open_score": "lin", "open_road": "f", "open_weights": "mnm_open_weights_v7b-divyaansh.json"}}'
python3 - $OUT $TAG <<'PY'
import sys
rows = [l.split("\t") for l in open(sys.argv[1]).read().split("\n") if l.strip()]
v = {k: float(x) for k, x in rows}
s = sorted(v.values())
print(f"[{sys.argv[2]}] mean {sum(s)/len(s):.3f}  worst-half {sum(s[:len(s)//2])/(len(s)//2):.3f}  "
      f"without F {sum(x for k, x in v.items() if k != 'realF')/(len(v)-1):.3f}  "
      f"worst: " + ", ".join(f"{k} {x:.3f}" for k, x in sorted(v.items(), key=lambda kv: kv[1])[:3]))
PY
