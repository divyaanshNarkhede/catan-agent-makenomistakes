"""Fit vbot's logistic value with options the main trainer lacks.

    python mnm/bots/vbot/vb_train.py DATA.npz[:weight] ... --nfeat 74 --C 1.0 --out OUT.json
        [--drop f1,f2] [--l1] [--bag K]

--nfeat keeps the first N features (74 = the main agent's list; 83 = with vbot's extras; files with
fewer columns cannot be used above their width). Dropped features get weight 0 but stay in the
list, so the agent's prefix check still holds. --bag averages K bootstrap fits (over games).
A ":w" suffix on a data file weights its samples.
"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vb_core as V  # noqa: E402


def load(specs, nfeat):
    Xs, ys, gs, ts, ws = [], [], [], [], []
    for k, spec in enumerate(specs):
        path, _, wt = spec.partition(":")
        d = np.load(path)
        x = d["X"].astype(np.float64)
        if x.shape[1] == len(V.BASE_FEATURES):
            x = np.concatenate([x, V.derived_np(x)], 1)
        assert x.shape[1] >= nfeat, f"{path} has {x.shape[1]} features < {nfeat}"
        Xs.append(x[:, :nfeat])
        ys.append(d["y"])
        gs.append(d["g"] + 100_000_000 * k)
        ts.append(d["t"])
        ws.append(np.full(len(d["y"]), float(wt) if wt else 1.0))
        print(f"{path}: {len(d['y'])} samples, weight {ws[-1][0]}")
    return (np.concatenate(Xs), np.concatenate(ys), np.concatenate(gs), np.concatenate(ts),
            np.concatenate(ws))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--nfeat", type=int, default=74)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--drop", default="")
    ap.add_argument("--l1", action="store_true")
    ap.add_argument("--bag", type=int, default=0)
    ap.add_argument("--max-samples", type=int, default=2_500_000)
    args = ap.parse_args(argv)
    X, y, g, t, w = load(args.data, args.nfeat)
    names = list(V.FEATURES[:args.nfeat])
    if len(y) > args.max_samples:
        idx = np.random.default_rng(0).choice(len(y), args.max_samples, replace=False)
        X, y, g, t, w = X[idx], y[idx], g[idx], t[idx], w[idx]
    drop = [names.index(n) for n in args.drop.split(",") if n]
    keep = [i for i in range(len(names)) if i not in drop]
    games = np.unique(g)
    val_games = set(np.random.default_rng(1).choice(games, max(1, len(games) // 10), replace=False))
    val = np.isin(g, list(val_games))
    mu = X[~val].mean(0)
    sd = X[~val].std(0)
    sd[sd < 1e-9] = 1.0
    Z = (X - mu) / sd
    Zk = Z[:, keep]

    def fit(rows):
        m = LogisticRegression(C=args.C, max_iter=3000,
                               **({"penalty": "l1", "solver": "saga"} if args.l1 else {}))
        m.fit(Zk[rows], y[rows], sample_weight=w[rows])
        return m.coef_[0], m.intercept_[0]

    tr = np.where(~val)[0]
    if args.bag:
        rng = np.random.default_rng(2)
        tr_games = np.unique(g[tr])
        by_game = {}
        for r in tr:
            by_game.setdefault(g[r], []).append(r)
        cs, bs = [], []
        for _ in range(args.bag):
            pick = rng.choice(tr_games, len(tr_games), replace=True)
            rows = np.concatenate([by_game[x] for x in pick])
            c, b = fit(rows)
            cs.append(c)
            bs.append(b)
        coef_k, icpt = np.mean(cs, 0), float(np.mean(bs))
    else:
        coef_k, icpt = fit(tr)
    coef = np.zeros(len(names))
    coef[keep] = coef_k
    z = Z[val] @ coef + icpt
    pv = 1 / (1 + np.exp(-z))
    print(f"{len(y)} samples, {len(games)} games; val log-loss {log_loss(y[val], pv):.4f} "
          f"accuracy {((pv > 0.5) == y[val]).mean():.4f} AUC {roc_auc_score(y[val], pv):.4f}")
    order = np.argsort(-np.abs(coef))
    print("top weights (per sd): " + "  ".join(f"{names[i]} {coef[i]:+.3f}" for i in order[:16]))
    with open(args.out, "w") as fh:
        json.dump(dict(features=names, mu=mu.tolist(), sd=sd.tolist(), coef=coef.tolist(),
                       intercept=float(icpt), data=args.data, C=args.C, drop=args.drop,
                       l1=args.l1, bag=args.bag), fh)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
