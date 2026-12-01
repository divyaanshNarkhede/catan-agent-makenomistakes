#!/bin/bash
# Policy iteration, step 2: data from v1 (lv2a + disc) vs F. Fit with only the agent's seat (a) or
# both seats (b), keep the hand-set discard weight, play F.
cd ~/catan-agent-hackathon && source .venv/bin/activate
until grep -q saved mnm/runs/gen_lv2.log; do sleep 5; done
python -m mnm.tools.train mnm/runs/data_f2.npz mnm/runs/data_lv2.npz --agent-seat-only \
  --out mnm/agent/mnm_value_lv4a.json | head -6
python -m mnm.tools.train mnm/runs/data_f2.npz mnm/runs/data_lv2.npz \
  --out mnm/agent/mnm_value_lv4b.json | head -6
for v in lv4a lv4b; do
  python -m mnm.tools.arena --a mnm/agent/agent.py --a-params "{\"weights\": \"mnm_value_$v.json\"}" \
    --b examples/f_agent.py --games 400 --workers 2 --log mnm/runs/${v}_vs_f.jsonl --quiet \
    | head -14 | sed "s/^/[$v] /"
done
