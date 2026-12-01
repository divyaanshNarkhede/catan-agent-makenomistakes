"""Fit V(s) = P(win | s) by logistic regression on mnm_core features, and write the agent's weights.

    python -m mnm.tools.train mnm/runs/data_f1.npz [more.npz] --out mnm/agent/mnm_value.json

Games, not positions, are split into train and validation, so positions of one game never sit on
both sides. Prints validation log-loss and accuracy, overall and by game phase, and the weights.
"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "agent"))
import mnm_core as C  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--max-samples", type=int, default=2_000_000)
    ap.add_argument("--agent-seat-only", action="store_true",
                    help="from files recorded with an agent seat, keep only that seat's positions")
    ap.add_argument("--phase", action="store_true",
                    help="add every feature times the game phase (vp_me + vp_op) / 20")
    args = ap.parse_args(argv)

    parts = [np.load(p) for p in args.data]
    Xs, ys, gs, ts = [], [], [], []
    for k, p in enumerate(parts):
        x = p["X"].astype(np.float64)
        if x.shape[1] == len(C.BASE_FEATURES):        # saved before the derived features existed
            x = np.concatenate([x, C.derived_np(x)], 1)
        assert x.shape[1] == len(C.FEATURES), "data from an unknown feature list"
        keep = np.ones(len(x), bool)
        if args.agent_seat_only and "who" in p and p["who"].any():
            keep = p["who"] == 1
        Xs.append(x[keep])
        ys.append(p["y"][keep])
        gs.append(p["g"][keep] + 10_000_000 * k)
        ts.append(p["t"][keep])
        print(f"{args.data[k]}: {keep.sum()} positions kept")
    names = list(C.FEATURES)
    X = np.concatenate(Xs)
    y = np.concatenate(ys)
    g = np.concatenate(gs)
    t = np.concatenate(ts)
    if args.phase:
        ph = C.phase_np(X)
        X = np.concatenate([X, X * ph[:, None]], 1)
        names = names + [n + "*ph" for n in names]
    if len(y) > args.max_samples:
        idx = np.random.default_rng(0).choice(len(y), args.max_samples, replace=False)
        X, y, g, t = X[idx], y[idx], g[idx], t[idx]
    games = np.unique(g)
    val_games = set(np.random.default_rng(1).choice(games, max(1, len(games) // 10), replace=False))
    val = np.array([x in val_games for x in g])
    mu = X[~val].mean(0)
    sd = X[~val].std(0)
    sd[sd < 1e-9] = 1.0
    Z = (X - mu) / sd
    model = LogisticRegression(C=args.C, max_iter=2000)
    model.fit(Z[~val], y[~val])
    pv = model.predict_proba(Z[val])[:, 1]
    print(f"{len(y)} samples ({(~val).sum()} train, {val.sum()} val) from {len(games)} games")
    print(f"val log-loss {log_loss(y[val], pv):.4f}  accuracy {((pv > 0.5) == y[val]).mean():.4f}  "
          f"AUC {roc_auc_score(y[val], pv):.4f}")
    for lo, hi in ((0, 10), (10, 30), (30, 60), (60, 90), (90, 1000)):
        m = (t[val] >= lo) & (t[val] < hi)
        if m.sum() > 100:
            print(f"  turns {lo:3d}-{hi:4d}: n {m.sum():7d}  log-loss {log_loss(y[val][m], pv[m], labels=[0, 1]):.4f}"
                  f"  accuracy {((pv[m] > 0.5) == y[val][m]).mean():.4f}")
    coef = model.coef_[0]
    order = np.argsort(-np.abs(coef))
    print("weights (per standard deviation):")
    for i in order:
        print(f"  {names[i]:12s} {coef[i]:+.4f}   (mean {mu[i]:.3f}, sd {sd[i]:.3f})")
    with open(args.out, "w") as fh:
        json.dump(dict(features=names, mu=mu.tolist(), sd=sd.tolist(), coef=coef.tolist(),
                       intercept=float(model.intercept_[0]), data=args.data,
                       phase=bool(args.phase)), fh)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
