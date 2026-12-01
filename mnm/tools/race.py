"""Evolve the agent by making candidates fight a pool of bots: successive halving.

    python -m mnm.tools.race --cands 16 --rounds 4 --games0 60 --workers 4 --out mnm/runs/race1.json \
        --pool F=examples/f_agent.py --pool hbot=mnm/bots/hbot/agent.py@{...} ...

Candidates are the champion's parameters (mnm/agent defaults, candidate 0, the control) and random
mutations of them: each feature group's weights scaled by exp(sigma * N(0,1)) (mnm_core
FEATURE_GROUPS), and the hand-set discard weight resampled. Every round, all survivors play the
same fresh paired games (each board from both seats) spread evenly over the pool's opponents; the
better half by cumulative win rate survives and the next round doubles the games. Common seeds
within a round make the comparison between candidates paired, which removes most board and dice
luck from their differences. The final report ranks candidates by win rate against the pool and by
robustness (mean over the worse half of opponents).
"""
from catan_kit._patch import ensure_hash_seed

if __name__ == "__main__":
    ensure_hash_seed()

import argparse
import json
import math
import multiprocessing as mp
import random
import sys
import time

from catan_kit.match import DEFAULT_KEY
from mnm.tools.arena import run_chunk
from mnm.tools.tournament import parse_bot

GROUPS = ["vp", "prod", "build", "dev", "road", "hand"]
AGENT = "mnm/agent/agent.py"


def mutate(rng, sigma, base=None):
    """A random neighbour of `base` (default: v2's own settings, all scales 1)."""
    if not base:
        gs = {g: round(math.exp(sigma * rng.gauss(0, 1)), 3) for g in GROUPS}
        disc = round(-0.05 - 0.3 * rng.random(), 3)
        return {"gscale": gs, "w": {"disc_me": disc}}
    bg = base.get("gscale", {})
    gs = {g: round(bg.get(g, 1.0) * math.exp(sigma * rng.gauss(0, 1)), 3) for g in GROUPS}
    bd = base.get("w", {}).get("disc_me", -0.15)
    disc = round(min(-0.02, max(-0.6, bd + 0.08 * rng.gauss(0, 1))), 3)
    out = dict(base)                    # keep everything else, e.g. the weights file
    out.update({"gscale": gs, "w": {"disc_me": disc}})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", action="append", required=True)
    ap.add_argument("--cands", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--games0", type=int, default=60, help="games per candidate in round 1")
    ap.add_argument("--sigma", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--seed0", type=int, default=880000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default=None, help="JSON params to mutate around (candidate 0)")
    ap.add_argument("--with-default", action="store_true",
                    help="also enter the agent's defaults ({}) as candidate 1, as a second control")
    args = ap.parse_args(argv)
    rng = random.Random(args.seed)
    pool = [parse_bot(s) for s in args.pool]
    base = json.loads(args.base) if args.base else {}
    cands = [base] + ([{}] if args.with_default and base else [])
    cands += [mutate(rng, args.sigma, base) for _ in range(args.cands - len(cands))]
    alive = list(range(len(cands)))
    wins = {i: {p[0]: 0 for p in pool} for i in alive}
    games = {i: {p[0]: 0 for p in pool} for i in alive}
    next_seed = args.seed0
    t0 = time.time()
    history = []
    with mp.get_context("fork").Pool(args.workers) as mpool:
        for r in range(args.rounds):
            n = args.games0 * 2 ** r
            per_opp = max(2, (n // len(pool)) // 2 * 2)
            jobs, tags = [], []
            for k, (pname, ppath, pparams) in enumerate(pool):
                boards = [(next_seed + k * 10000 + j // 2, j) for j in range(per_opp)]
                for i in alive:
                    for c in range(0, per_opp, 10):
                        jobs.append((AGENT, ppath, cands[i] or None, pparams, boards[c:c + 10],
                                     DEFAULT_KEY, True))
                        tags.append((i, pname))
            next_seed += 100000
            for (i, pname), recs in zip(tags, mpool.imap(run_chunk, jobs)):
                for rec in recs:
                    games[i][pname] += 1
                    wins[i][pname] += rec["winner"] == "a"
            def score(i):
                return sum(wins[i].values()) / max(1, sum(games[i].values()))
            ranked = sorted(alive, key=score, reverse=True)
            print(f"round {r + 1}: {per_opp} games per opponent per candidate, "
                  f"{time.time() - t0:.0f} s", flush=True)
            for i in ranked:
                per = " ".join(f"{p}:{wins[i][p] / max(1, games[i][p]):.2f}" for p in wins[i])
                print(f"  cand {i:2d} win {score(i):.3f} ({sum(games[i].values())} games)  {per}  "
                      f"{json.dumps(cands[i])}", flush=True)
            history.append([(i, score(i)) for i in ranked])
            if r < args.rounds - 1:
                alive = ranked[:max(2, len(ranked) // 2)]
    result = dict(cands=cands, wins=wins, games=games, history=history, pool=args.pool)
    with open(args.out, "w") as fh:
        json.dump(result, fh)
    best = history[-1][0][0]
    print(f"best candidate {best}: {json.dumps(cands[best])}")


if __name__ == "__main__":
    sys.exit(main())
