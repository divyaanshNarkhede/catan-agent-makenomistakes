#!/bin/bash
# v7 value candidates head-to-head vs v6n-divyaansh's profile (MIX), on Divyaansh's laptop, extra
# fresh seeds 1330000 / 1340000 (the team machine's batch 4 uses 1270000 / 1280000), 400 games each.
cd "$(dirname "$0")/../.."
MIX='{"weights": "mnm_value_mix1.json"}'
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
C[bm_rr3]='{"mix": [["mnm_value_lvsb.json", 0.25], ["mnm_value_lvsm.json", 0.25], ["mnm_value_rr3.json", 0.5]]}'
for c in b_rrm m_rrm m_rr3 b_rr3_rrm bm_rr3_rrm b_rrn bm_rr3 lvsm rrm rrn; do
  for s in 1330000 1340000; do
    f=mnm/runs/v7h2h_${c}_$s-divyaansh
    PYTHONHASHSEED=0 .venv/bin/python -m mnm.tools.arena --a mnm/agent/agent.py --a-params "${C[$c]}" \
      --b mnm/agent/agent.py --b-params "$MIX" --seed0 $s --games 400 --workers 14 --quiet \
      --log $f.jsonl > $f.txt
    echo "[$c vs v6n $s] $(sed -n '3p' $f.txt)"
  done
done
