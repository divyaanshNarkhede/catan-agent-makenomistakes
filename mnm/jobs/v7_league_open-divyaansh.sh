#!/bin/bash
# League (same 11 opponents and seeds as v6n's, seed0 1400000) for v6n's value with the v7b and v7s
# openings (refitted away from F).
cd ~/catan-agent-hackathon
op() { echo "{\"weights\": \"mnm_value_mix1.json\", \"opening\": {\"open_mode\": \"lookahead\", \"open_score\": \"lin\", \"open_road\": \"f\", \"open_weights\": \"mnm_open_weights_$1-divyaansh.json\"}}"; }
bash mnm/jobs/v7_league-divyaansh.sh v7b "$(op v7b)" | grep "^\["
bash mnm/jobs/v7_league-divyaansh.sh v7s "$(op v7s)" | grep "^\["
