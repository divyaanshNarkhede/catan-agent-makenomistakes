#!/bin/bash
# MLP value on the F-vs-F data, then play F with it (discard term added on top of the logit).
cd ~/catan-agent-hackathon && source .venv/bin/activate
python -m mnm.tools.train_mlp mnm/runs/data_f2.npz --out mnm/agent/mnm_mlp1.npz --epochs 8
for w in -0.15; do
python -m mnm.tools.arena --a mnm/agent/agent.py \
  --a-params "{\"mode\": \"mlp\", \"mlp\": \"mnm_mlp1.npz\", \"w\": {\"disc_me\": $w}}" \
  --b examples/f_agent.py --games 400 --workers 2 --log mnm/runs/mlp1_vs_f.jsonl --quiet | head -24
done
