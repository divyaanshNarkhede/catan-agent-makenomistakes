#!/bin/bash
# Final check on a held-out set no version has played and no choice has used: boards seed0 9900000,
# dice key "final-check-divyaansh". Exact packages, 800 games each, one process per 100 games.
# v8-divyaansh (candidate) and v6n-divyaansh (uploaded, 1st on the leaderboard), v7 for reference.
cd ~/catan-agent-hackathon && source .venv/bin/activate
A="--games 800 --seed0 9900000 --key final-check-divyaansh --workers 8 --quiet --chunk 100"
h() {  # tag a-package b-path
  f=mnm/runs/final_$1-divyaansh
  python -m mnm.tools.arena --a $2 --b $3 $A --log $f.jsonl > $f.txt
  echo "[$1] $(sed -n '3p' $f.txt) | $(grep -A1 "^A's clock" $f.txt | tail -1 | cut -c1-90)"
}
P=mnm/submit
h v8_vs_f $P/v8-divyaansh/agent.py examples/f_agent.py
h v6n_vs_f $P/v6n-divyaansh/agent.py examples/f_agent.py
h v7_vs_f $P/v7-divyaansh/agent.py examples/f_agent.py
h v8_vs_v6n $P/v8-divyaansh/agent.py $P/v6n-divyaansh/agent.py
h v8_vs_v7 $P/v8-divyaansh/agent.py $P/v7-divyaansh/agent.py
h v8_vs_rulebot $P/v8-divyaansh/agent.py submissions/v0-rulebot/agent.py
h v6n_vs_rulebot $P/v6n-divyaansh/agent.py submissions/v0-rulebot/agent.py
h v8_vs_v5 $P/v8-divyaansh/agent.py $P/v5/agent.py
h v6n_vs_v5 $P/v6n-divyaansh/agent.py $P/v5/agent.py
