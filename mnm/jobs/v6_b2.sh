#!/bin/bash
# v6 batch 2 (14:00 IST): the 50/50 lvsb+rr3 logit mix won batch 1 (0.590 / 0.585 vs v5's profile).
# Sweep the mix and bigger ensembles. Fresh seeds 1230000 / 1240000. Each candidate vs MIX, vs v5's
# profile and vs fast F, 400 games per run.
cd ~/catan-agent-hackathon && source .venv/bin/activate
V5='{"weights": "mnm_value_lvsb.json"}'
MIX='{"mix": [["mnm_value_lvsb.json", 0.5], ["mnm_value_rr3.json", 0.5]]}'
declare -A C
C[m3]='{"mix": [["mnm_value_lvsb.json", 0.7], ["mnm_value_rr3.json", 0.3]]}'
C[m7]='{"mix": [["mnm_value_lvsb.json", 0.3], ["mnm_value_rr3.json", 0.7]]}'
C[mc]='{"mix": [["mnm_value_lvsb.json", 0.34], ["mnm_value_lvsc.json", 0.33], ["mnm_value_rr3.json", 0.33]]}'
C[mr]='{"mix": [["mnm_value_lvsb.json", 0.5], ["mnm_value_rr3.json", 0.25], ["mnm_value_rr10.json", 0.25]]}'
C[m4]='{"mix": [["mnm_value_lvsb.json", 0.25], ["mnm_value_lvsc.json", 0.25], ["mnm_value_rr3.json", 0.25], ["mnm_value_rr10.json", 0.25]]}'
C[mlg]='{"mix": [["mnm_value_lvsb.json", 0.4], ["mnm_value_rr3.json", 0.4], ["mnm_value_lg83.json", 0.2]]}'
C[md1]='{"mix": [["mnm_value_lvsb.json", 0.5], ["mnm_value_rr3.json", 0.5]], "w": {"disc_me": -0.10}}'
C[md2]='{"mix": [["mnm_value_lvsb.json", 0.5], ["mnm_value_rr3.json", 0.5]], "w": {"disc_me": -0.22}}'
G="--games 400 --workers 8 --quiet"
run() {  # name params opponent opp-params seed
  python -m mnm.tools.arena --a mnm/agent/agent.py --a-params "$2" --b $3 ${4:+--b-params "$4"} \
    --seed0 $5 $G --log mnm/runs/v6b2_$1_$5.jsonl > mnm/runs/v6b2_$1_$5.txt
  echo "[$1 $5] $(sed -n '3p' mnm/runs/v6b2_$1_$5.txt)"
}
for s in 1230000 1240000; do
  run mix_v5 "$MIX" mnm/agent/agent.py "$V5" $s
  run mix_f "$MIX" mnm/bots/fastf/agent.py "" $s
  for c in m3 m7 mc mr m4 mlg md1 md2; do
    run ${c}_mix "${C[$c]}" mnm/agent/agent.py "$MIX" $s
    run ${c}_v5 "${C[$c]}" mnm/agent/agent.py "$V5" $s
    run ${c}_f "${C[$c]}" mnm/bots/fastf/agent.py "" $s
  done
done
