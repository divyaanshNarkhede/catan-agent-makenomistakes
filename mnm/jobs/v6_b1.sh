#!/bin/bash
# v6 batch 1 (14:05 IST): which value + opening to put in v5's setup. Fresh seeds 1210000 / 1220000.
# Head-to-head vs v5's general profile (lvsb, v2a opening; the F lookahead stays off vs non-F), and
# vs fast F without the lookahead (it adds about the same to every value). 400 games per run.
cd ~/catan-agent-hackathon && source .venv/bin/activate
V5='{"weights": "mnm_value_lvsb.json"}'
RR3='{"weights": "mnm_value_rr3.json"}'
MIX='{"mix": [["mnm_value_lvsb.json", 0.5], ["mnm_value_rr3.json", 0.5]]}'
V5A='{"weights": "mnm_value_lvsb.json", "opening": {"open_mode": "lookahead", "open_score": "lin", "open_road": "f", "open_weights": "mnm_open_weights_v5a.json"}}'
G="--games 400 --workers 8 --quiet"
run() {  # name params opponent opp-params seed
  python -m mnm.tools.arena --a mnm/agent/agent.py --a-params "$2" --b $3 ${4:+--b-params "$4"} \
    --seed0 $5 $G --log mnm/runs/v6b1_$1_$5.jsonl > mnm/runs/v6b1_$1_$5.txt
  echo "[$1 $5] $(sed -n '3p' mnm/runs/v6b1_$1_$5.txt) | $(grep 'wall clock' mnm/runs/v6b1_$1_$5.txt)"
}
for s in 1210000 1220000; do
  run rr3_h2h "$RR3" mnm/agent/agent.py "$V5" $s
  run mix_h2h "$MIX" mnm/agent/agent.py "$V5" $s
  run v5a_h2h "$V5A" mnm/agent/agent.py "$V5" $s
  run v5_f "$V5" mnm/bots/fastf/agent.py "" $s
  run rr3_f "$RR3" mnm/bots/fastf/agent.py "" $s
  run mix_f "$MIX" mnm/bots/fastf/agent.py "" $s
  run v5a_f "$V5A" mnm/bots/fastf/agent.py "" $s
done
