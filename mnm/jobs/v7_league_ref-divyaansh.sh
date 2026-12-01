#!/bin/bash
# League baselines for v7 selection: v6n-divyaansh's profile (MIX) and v5's profile (lvsb).
cd ~/catan-agent-hackathon
while pgrep -f v4tn_test-divyaansh.sh > /dev/null; do sleep 5; done
bash mnm/jobs/v7_league-divyaansh.sh v6n '{"weights": "mnm_value_mix1.json"}' | grep "^\[" 
bash mnm/jobs/v7_league-divyaansh.sh v5 '{"weights": "mnm_value_lvsb.json"}' | grep "^\["
