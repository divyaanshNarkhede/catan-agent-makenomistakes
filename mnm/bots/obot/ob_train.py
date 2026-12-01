"""Fit the opening score: logistic P(A wins) from the two sides' opening features.

    python mnm/bots/obot/ob_train.py mnm/runs/ob_open1.npz --out mnm/bots/obot/ob_open_weights.json
    python mnm/bots/obot/ob_train.py mnm/runs/ob_open_v2a.npz --asym --out ...   # v2 vs F data

Symmetric (default): logit = b + w . (A - B). A and B are the first and second seat (ob_gen.py) or
the explored seat and its opponent (ob_gen_v2.py, which also records whether A sat first; that
indicator is then a feature too). The weights, applied to (mine - theirs), rank finished drafts.

Asymmetric (--asym): logit = b + c * first + w_me . A - w_op . B, for data where the two sides play
different middle games (v2 against F): our configuration and theirs need not weigh the same.
Written as coef (w_me) and coef_op (w_op); ob_opening scores w_me . mine - w_op . theirs.

Games are split 85/15 at random for validation; the production-only model (F's view) is fitted on
the same split for comparison.
"""
import argparse
import json
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss


def fit(X, y, tr, va, C):
    sd = X[tr].std(0)
    sd[sd < 1e-9] = 1.0
    m = LogisticRegression(C=C, max_iter=5000)
    m.fit(X[tr] / sd, y[tr])
    p = m.predict_proba(X[va] / sd)[:, 1]
    return m, sd, log_loss(y[va], p), ((p > 0.5) == y[va]).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--asym", action="store_true")
    args = ap.parse_args()
    parts = [np.load(p) for p in args.data]
    names = [str(x) for x in parts[0]["names"]]
    nf = len(names)
    A = np.concatenate([p["A"] for p in parts]).astype(np.float64)
    B = np.concatenate([p["B"] for p in parts]).astype(np.float64)
    y = np.concatenate([p["y"] for p in parts])
    has_first = all("first" in p.files for p in parts)
    first = (np.concatenate([p["first"] for p in parts]) * 2 - 1)[:, None] if has_first else None
    n = len(y)
    va = np.random.default_rng(0).random(n) < 0.15
    tr = ~va
    print(f"{n} games, A wins {y.mean():.3f}" + (f", A first in {(first > 0).mean():.3f}"
                                                if has_first else ""))
    base = [names.index(k) for k in ("prod", "variety")]
    Xb = (A - B)[:, base]
    if has_first:
        Xb = np.concatenate([Xb, first], 1)
    _, _, ll0, acc0 = fit(Xb, y, tr, va, 1.0)
    print(f"production+variety only (F's view): val log-loss {ll0:.4f} acc {acc0:.4f}")
    D = A - B
    Xs = np.concatenate([D, first], 1) if has_first else D
    res = {}
    for kind, X in (("sym", Xs), ("asym", np.concatenate([A, B] + ([first] if has_first else []), 1))):
        best = None
        for C in (0.03, 0.1, 0.3, 1.0):
            m, sd, ll, acc = fit(X, y, tr, va, C)
            if best is None or ll < best[2]:
                best = (m, sd, ll, acc, C)
        res[kind] = (X, best)
        print(f"{kind:4s}: best C={best[4]}  val log-loss {best[2]:.4f}  acc {best[3]:.4f}")
    kind = "asym" if args.asym else "sym"
    X, (m, sd, ll, acc, C) = res[kind]
    sd = X.std(0)
    sd[sd < 1e-9] = 1.0
    m = LogisticRegression(C=C, max_iter=5000).fit(X / sd, y)    # refit on all games
    w = m.coef_[0]
    out = dict(features=names, sd=[1.0] * nf, C=C, val_logloss=ll, games=int(n), data=args.data,
               kind=kind, intercept=float(m.intercept_[0]))
    if kind == "sym":
        out["coef"] = (w[:nf] / sd[:nf]).tolist()           # per raw unit; sd stored as 1
        out["first"] = float(w[nf] / sd[nf]) if has_first else float(m.intercept_[0])
        rows = [(names[i], out["coef"][i], None) for i in range(nf)]
    else:
        out["coef"] = (w[:nf] / sd[:nf]).tolist()
        out["coef_op"] = (-w[nf:2 * nf] / sd[nf:2 * nf]).tolist()   # score = coef.mine - coef_op.theirs
        out["first"] = float(w[2 * nf] / sd[2 * nf]) if has_first else 0.0
        rows = [(names[i], out["coef"][i], out["coef_op"][i]) for i in range(nf)]
    print(f"{kind} weights per raw unit (a 6/8 tile is 0.139 production)"
          + ("   [mine | theirs]" if kind == "asym" else ""))
    for name, a, b in sorted(rows, key=lambda r: -abs(r[1])):
        print(f"  {name:10s} {a:+8.3f}" + (f"   {b:+8.3f}" if b is not None else ""))
    print(f"first-seat term {out['first']:+.4f}, intercept {out['intercept']:+.4f}")
    with open(args.out, "w") as fh:
        json.dump(out, fh)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
