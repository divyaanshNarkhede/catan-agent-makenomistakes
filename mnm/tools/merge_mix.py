"""Fold a logit mix of linear value fits into one weights file the agent loads as usual.

    python -m mnm.tools.merge_mix --mix mnm_value_lvsb.json 0.5 --mix mnm_value_rr3.json 0.5 \
        --out mnm/agent/mnm_value_mix1.json

z = sum alpha_i z_i is linear in the raw features, so the mix is one model. The file stores, per
feature, the mu that the agent's mix mode uses for hand-set overrides (the first fit that has the
feature), so `{"weights": <out>}` plays exactly like `{"mix": [...]}`. Paths are inside mnm/agent.
"""
import argparse
import json
import os
import sys

AGENT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "agent")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mix", nargs=2, action="append", required=True, metavar=("FILE", "ALPHA"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    w, b, mu, sd, names = [], 0.0, {}, {}, []
    for path, alpha in args.mix:
        alpha = float(alpha)
        with open(os.path.join(AGENT, path)) as fh:
            d = json.load(fh)
        assert not d.get("phase"), path
        nb = len(d["features"])
        assert names[:nb] == d["features"][:len(names)] or not names, path
        if nb > len(names):
            names = list(d["features"])
        wi = [c / s for c, s in zip(d["coef"], d["sd"])]
        w += [0.0] * (nb - len(w))
        for j, c in enumerate(wi):
            w[j] += alpha * c
        b += alpha * (d["intercept"] - sum(c * m for c, m in zip(wi, d["mu"])))
        for j, (m, s) in enumerate(zip(d["mu"], d["sd"])):
            mu.setdefault(j, m)
            sd.setdefault(j, s)
    n = len(names)
    mu_l = [mu[j] for j in range(n)]
    sd_l = [sd[j] for j in range(n)]
    coef = [w[j] * sd_l[j] for j in range(n)]
    intercept = b + sum(w[j] * mu_l[j] for j in range(n))
    with open(args.out, "w") as fh:
        json.dump(dict(features=names, mu=mu_l, sd=sd_l, coef=coef, intercept=intercept,
                       mix=[[p, float(a)] for p, a in args.mix], phase=False), fh)
    print(f"wrote {args.out}: {n} features from {len(args.mix)} fits")


if __name__ == "__main__":
    sys.exit(main())
