"""Fit V(s) = P(win | s) with a small MLP, for comparison with the logistic fit (mnm.tools.train).

    python -m mnm.tools.train_mlp mnm/runs/data_f2.npz [more.npz] --out mnm/agent/mnm_mlp.npz

Same features, same game-level validation split as train.py. Saves standardisation and weights as
plain numpy arrays, so the agent evaluates the network with numpy alone.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "agent"))
import mnm_core as C  # noqa: E402


def load(paths, agent_only_from=None):
    Xs, ys, gs, ts = [], [], [], []
    for k, p in enumerate(paths):
        d = np.load(p)
        x = d["X"].astype(np.float32)
        if x.shape[1] == len(C.BASE_FEATURES):
            x = np.concatenate([x, C.derived_np(x).astype(np.float32)], 1)
        keep = np.ones(len(x), bool)
        if agent_only_from and p in agent_only_from and "who" in d:
            keep = d["who"] == 1
        Xs.append(x[keep]); ys.append(d["y"][keep]); gs.append(d["g"][keep] + 10_000_000 * k)
        ts.append(d["t"][keep])
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(gs), np.concatenate(ts)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hidden", default="64,32")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--wd", type=float, default=1e-5)
    args = ap.parse_args(argv)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    X, y, g, t = load(args.data)
    games = np.unique(g)
    val_games = set(np.random.default_rng(1).choice(games, max(1, len(games) // 10), replace=False))
    val = np.array([x in val_games for x in g])
    mu = X[~val].mean(0)
    sd = X[~val].std(0)
    sd[sd < 1e-6] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)
    sizes = [Z.shape[1]] + [int(h) for h in args.hidden.split(",")] + [1]
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [torch.nn.Linear(a, b), torch.nn.ReLU()]
    net = torch.nn.Sequential(*layers[:-1])
    opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=args.wd)
    lossf = torch.nn.BCEWithLogitsLoss()
    Ztr, ytr = torch.from_numpy(Z[~val]), torch.from_numpy(y[~val].astype(np.float32))
    Zva, yva = torch.from_numpy(Z[val]), torch.from_numpy(y[val].astype(np.float32))
    n = len(ytr)
    t0 = time.time()
    for ep in range(args.epochs):
        perm = torch.randperm(n)
        net.train()
        for i in range(0, n, 1024):
            idx = perm[i:i + 1024]
            opt.zero_grad()
            loss = lossf(net(Ztr[idx]).squeeze(1), ytr[idx])
            loss.backward()
            opt.step()
        for gr in opt.param_groups:
            gr["lr"] *= 0.7
        net.eval()
        with torch.no_grad():
            pv = torch.sigmoid(net(Zva).squeeze(1))
            vl = lossf(net(Zva).squeeze(1), yva).item()
            acc = ((pv > 0.5).float() == yva).float().mean().item()
        print(f"epoch {ep + 1}: val log-loss {vl:.4f} accuracy {acc:.4f}  ({time.time() - t0:.0f} s)",
              flush=True)
    Ws = [m.weight.detach().numpy().T.copy() for m in net if isinstance(m, torch.nn.Linear)]
    bs = [m.bias.detach().numpy().copy() for m in net if isinstance(m, torch.nn.Linear)]
    arrays = dict(mu=mu, sd=sd, names=np.array(C.FEATURES), nlayers=np.array(len(Ws)))
    for i, (W, b) in enumerate(zip(Ws, bs)):
        arrays[f"W{i}"] = W
        arrays[f"b{i}"] = b
    np.savez(args.out, **arrays)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
