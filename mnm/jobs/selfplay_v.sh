#!/bin/bash
# Value fitted on v2-vs-v2 self-play: (a) with the F-vs-F data, (b) alone. Each tested against fast F
# (paired with v2's 295/400 on seeds 990000) and head-to-head against v2 (seeds 660000).
cd ~/catan-agent-hackathon && source .venv/bin/activate
python -m mnm.tools.train mnm/runs/data_f2.npz mnm/runs/data_self.npz --out mnm/agent/mnm_value_lvsa.json | grep -E "samples|val log"
python -m mnm.tools.train mnm/runs/data_self.npz --out mnm/agent/mnm_value_lvsb.json | grep -E "samples|val log"
for v in lvsa lvsb; do
  python -m mnm.tools.arena --a mnm/agent/agent.py --a-params "{\"weights\": \"mnm_value_$v.json\"}" \
    --b mnm/bots/fastf/agent.py --games 400 --workers 3 --log mnm/runs/${v}_vs_fastf.jsonl --quiet | sed -n '3p' | sed "s/^/[$v vs fastF] /"
  python -m mnm.tools.arena --a mnm/agent/agent.py --a-params "{\"weights\": \"mnm_value_$v.json\"}" \
    --b mnm/agent/agent.py --games 400 --seed0 660000 --workers 3 --log mnm/runs/${v}_vs_v2.jsonl --quiet | sed -n '3p' | sed "s/^/[$v vs v2] /"
done
