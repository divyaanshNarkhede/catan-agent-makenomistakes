#!/bin/bash
# v2 (lv2a + disc + opening) with one hand-set weight nudged at a time, paired seeds 990000.
# Learned raw weights: sett_me -0.577, rlen_diff +0.159, road_me -1.093, army_me -0.545.
cd ~/catan-agent-hackathon && source .venv/bin/activate
run() {
  python -m mnm.tools.arena --a mnm/agent/agent.py --a-params "{\"w\": {\"disc_me\": -0.15, $2}}" \
    --b examples/f_agent.py --games 400 --workers 2 --log mnm/runs/nudge_$1.jsonl --quiet \
    | sed -n '3,5p' | sed "s/^/[$1] /"
}
run sett "\"sett_me\": -0.38"
run race "\"rlen_diff\": 0.40"
run road "\"road_me\": -0.60"
run army "\"army_me\": -0.20"
