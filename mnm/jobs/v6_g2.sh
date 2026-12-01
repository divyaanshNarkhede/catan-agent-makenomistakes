#!/bin/bash
# v6 fits on round-1 data (after v6_g1.sh), then batch 4: the new fits alone and in mixes.
#  lvsm: logistic outcome fit on MIX self-play (83 features).
#  rrm:  vbot's ranking fit (alpha 0, beta 3) on league outcome data + MIX self-play, ranking on
#        vbot's two rollout sets + the new MIX rollouts.
#  rrn:  same, ranking on the new MIX rollouts only, outcome data MIX self-play only.
# Batch 4 seeds 1270000 / 1280000, each candidate vs MIX, vs v5's profile, vs fast F (400 games).
cd ~/catan-agent-hackathon && source .venv/bin/activate
while pgrep -f v6_g1.sh > /dev/null; do sleep 5; done
R=mnm/runs
python -m mnm.tools.train $R/data_selfmix.npz --out mnm/agent/mnm_value_lvsm.json | grep -E "samples|val log" | sed 's/^/[lvsm] /' &
python mnm/tools/train_roll.py --mc $R/vb_league1.npz $R/vb_league2.npz $R/data_selfmix.npz \
  --roll $R/vb_roll1.npz $R/vb_roll2.npz $R/roll_m1.npz --nfeat 83 --alpha 0 --beta 3 \
  --out mnm/agent/mnm_value_rrm.json | sed 's/^/[rrm] /' &
python mnm/tools/train_roll.py --mc $R/data_selfmix.npz --roll $R/roll_m1.npz --nfeat 83 --alpha 0 \
  --beta 3 --out mnm/agent/mnm_value_rrn.json | sed 's/^/[rrn] /' &
wait
MIX='{"weights": "mnm_value_mix1.json"}'
V5='{"weights": "mnm_value_lvsb.json"}'
declare -A C
C[lvsm]='{"weights": "mnm_value_lvsm.json"}'
C[rrm]='{"weights": "mnm_value_rrm.json"}'
C[rrn]='{"weights": "mnm_value_rrn.json"}'
C[b_rrm]='{"mix": [["mnm_value_lvsb.json", 0.5], ["mnm_value_rrm.json", 0.5]]}'
C[m_rrm]='{"mix": [["mnm_value_lvsm.json", 0.5], ["mnm_value_rrm.json", 0.5]]}'
C[m_rr3]='{"mix": [["mnm_value_lvsm.json", 0.5], ["mnm_value_rr3.json", 0.5]]}'
C[b_rr3_rrm]='{"mix": [["mnm_value_lvsb.json", 0.5], ["mnm_value_rr3.json", 0.25], ["mnm_value_rrm.json", 0.25]]}'
C[bm_rr3_rrm]='{"mix": [["mnm_value_lvsb.json", 0.25], ["mnm_value_lvsm.json", 0.25], ["mnm_value_rr3.json", 0.25], ["mnm_value_rrm.json", 0.25]]}'
C[b_rrn]='{"mix": [["mnm_value_lvsb.json", 0.5], ["mnm_value_rrn.json", 0.5]]}'
G="--games 400 --workers 8 --quiet"
run() {  # name params opponent opp-params seed
  python -m mnm.tools.arena --a mnm/agent/agent.py --a-params "$2" --b $3 ${4:+--b-params "$4"} \
    --seed0 $5 $G --log mnm/runs/v6b4_$1_$5.jsonl > mnm/runs/v6b4_$1_$5.txt
  echo "[$1 $5] $(sed -n '3p' mnm/runs/v6b4_$1_$5.txt)"
}
for s in 1270000 1280000; do
  run mix_v5 "$MIX" mnm/agent/agent.py "$V5" $s
  run mix_f "$MIX" mnm/bots/fastf/agent.py "" $s
  for c in b_rrm m_rrm m_rr3 b_rr3_rrm bm_rr3_rrm b_rrn lvsm rrm rrn; do
    run ${c}_mix "${C[$c]}" mnm/agent/agent.py "$MIX" $s
    run ${c}_v5 "${C[$c]}" mnm/agent/agent.py "$V5" $s
    run ${c}_f "${C[$c]}" mnm/bots/fastf/agent.py "" $s
  done
done
