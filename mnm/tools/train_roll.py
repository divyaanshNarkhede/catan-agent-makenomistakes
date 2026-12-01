"""Fit vbot's value on outcome data plus rollout-labelled successors (mnm/tools/roll.py).
vbot's vb_train_roll.py on the main agent's mnm_core.

    python mnm/tools/train_roll.py --mc mnm/runs/data_f2.npz --roll mnm/runs/vb_roll1.npz \
        --alpha 1.0 --beta 1.0 --out mnm/bots/vbot/vb_value_r1.json

Objective, in standardised features z = (x - mu) / sd, value logit s = w.z + b:
    mean log-loss on the outcome data (MC labels 0/1)
  + alpha * mean soft log-loss on the rollout successors (label = mean rollout outcome)
  + beta  * mean over pairs of actions within one decision, weighted by |q_i - q_j|, of
            log(1 + exp(-sign(q_i - q_j) (s_i - s_j)))     (rank the actions as the rollouts do)
  + l2 * |w|^2
Starts from the plain outcome fit (warm start), minimised with L-BFGS. Writes the agent's JSON.
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "agent"))
import mnm_core as V  # noqa: E402


def logsig(x):
    return -np.logaddexp(0, -x)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mc", required=True, nargs="+")
    ap.add_argument("--roll", required=True, nargs="+")
    ap.add_argument("--nfeat", type=int, default=74)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--l2", type=float, default=1e-6)
    ap.add_argument("--mc-max", type=int, default=600_000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    nf = args.nfeat
    Xs, ys = [], []
    for path in args.mc:
        d = np.load(path)
        x = d["X"].astype(np.float64)
        if x.shape[1] == len(V.BASE_FEATURES):
            x = np.concatenate([x, V.derived_np(x)], 1)
        Xs.append(x[:, :nf])
        ys.append(d["y"].astype(np.float64))
    X, y = np.concatenate(Xs), np.concatenate(ys)
    if len(y) > args.mc_max:
        idx = np.random.default_rng(0).choice(len(y), args.mc_max, replace=False)
        X, y = X[idx], y[idx]
    R, q, dec = [], [], []
    for k, p in enumerate(args.roll):
        r = np.load(p)
        R.append(r["X"].astype(np.float64)[:, :nf])
        q.append(r["y"].astype(np.float64))
        dec.append(r["dec"] + 10_000_000_000 * k)
    R, q, dec = np.concatenate(R), np.concatenate(q), np.concatenate(dec)
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-9] = 1.0
    Z, ZR = (X - mu) / sd, (R - mu) / sd
    # pairs within a decision with different rollout values
    order = np.argsort(dec, kind="stable")
    pi, pj = [], []
    start = 0
    while start < len(order):
        end = start
        while end < len(order) and dec[order[end]] == dec[order[start]]:
            end += 1
        rows = order[start:end]
        for a in range(len(rows)):
            for b in range(a + 1, len(rows)):
                if q[rows[a]] != q[rows[b]]:
                    pi.append(rows[a])
                    pj.append(rows[b])
        start = end
    pi, pj = np.asarray(pi), np.asarray(pj)
    dq = q[pi] - q[pj]
    sgn, wpair = np.sign(dq), np.abs(dq)
    ndec = len(np.unique(dec))
    print(f"MC {len(y)} samples; rollouts {len(q)} successors in {ndec} decisions, {len(pi)} pairs")

    base = LogisticRegression(C=1.0, max_iter=2000).fit(Z, y)
    theta0 = np.concatenate([base.coef_[0], base.intercept_])

    def f(theta):
        w, b = theta[:-1], theta[-1]
        s = Z @ w + b
        p = 1 / (1 + np.exp(-s))
        loss = -np.mean(y * logsig(s) + (1 - y) * logsig(-s))
        g = Z.T @ (p - y) / len(y)
        gb = np.mean(p - y)
        sr = ZR @ w + b
        pr = 1 / (1 + np.exp(-sr))
        loss += args.alpha * -np.mean(q * logsig(sr) + (1 - q) * logsig(-sr))
        g += args.alpha * ZR.T @ (pr - q) / len(q)
        gb += args.alpha * np.mean(pr - q)
        if len(pi):
            m = sgn * (sr[pi] - sr[pj])
            loss += args.beta * np.sum(wpair * np.logaddexp(0, -m)) / len(pi)
            c = -args.beta * wpair * sgn / (1 + np.exp(m)) / len(pi)
            g += ZR[pi].T @ c - ZR[pj].T @ c
        loss += args.l2 * w @ w
        g += 2 * args.l2 * w
        return loss, np.concatenate([g, [gb]])

    def report(theta, tag):
        w, b = theta[:-1], theta[-1]
        sr = ZR @ w + b
        agree = np.mean(np.sign(sr[pi] - sr[pj]) == sgn) if len(pi) else float("nan")
        # does the argmax pick the decision's rollout-best action?
        hit = []
        for dd in np.unique(dec):
            rows = np.where(dec == dd)[0]
            if len(rows) > 1 and q[rows].max() > q[rows].min():
                hit.append(q[rows[np.argmax(sr[rows])]] == q[rows].max())
        s = Z @ w + b
        ll = -np.mean(y * logsig(s) + (1 - y) * logsig(-s))
        print(f"  {tag}: MC log-loss {ll:.4f}; pair agreement {agree:.3f}; argmax picks a "
              f"rollout-best action in {np.mean(hit):.3f} of decisions")

    report(theta0, "outcome fit only")
    res = minimize(f, theta0, jac=True, method="L-BFGS-B", options={"maxiter": 300})
    report(res.x, f"alpha {args.alpha} beta {args.beta}")
    w, b = res.x[:-1], res.x[-1]
    with open(args.out, "w") as fh:
        json.dump(dict(features=list(V.FEATURES[:nf]), mu=mu.tolist(), sd=sd.tolist(),
                       coef=w.tolist(), intercept=float(b), alpha=args.alpha, beta=args.beta,
                       roll=args.roll), fh)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
