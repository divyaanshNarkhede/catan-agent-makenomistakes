"""Round robin between bots, ranked the way the hackathon ranks groups.

    python -m mnm.tools.tournament --games 200 --workers 7 \
        --bot F=examples/f_agent.py \
        --bot lv=mnm/agent/agent.py \
        --bot hbot=mnm/bots/hbot/agent.py \
        --bot 'sbot2=mnm/bots/sbot/agent.py@{"depth": 2}'

Each bot is NAME=PATH, optionally followed by @JSON params passed to Agent(params=...). Every pair
plays --games games on the same paired boards (seed0 + i // 2, seats swapped within a board).
Prints the win-rate matrix, each bot's mean win rate, and its robustness: the mean win rate against
the worse half of its opponents (PROBLEM_STATEMENT section 9.1). Game logs go to --log.
"""
from catan_kit._patch import ensure_hash_seed

if __name__ == "__main__":
    ensure_hash_seed()

import argparse
import itertools
import json
import multiprocessing as mp
import sys
import time

from catan_kit.match import DEFAULT_KEY
from mnm.tools.arena import run_chunk


def parse_bot(spec):
    name, rest = spec.split("=", 1)
    params = None
    if "@" in rest:
        rest, js = rest.split("@", 1)
        params = json.loads(js)
    return name, rest, params


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bot", action="append", required=True)
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--seed0", type=int, default=770000)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--chunk", type=int, default=10)
    ap.add_argument("--log", default=None)
    ap.add_argument("--only-vs", default=None, help="play only pairs that include this bot")
    args = ap.parse_args(argv)
    bots = [parse_bot(s) for s in args.bot]
    names = [b[0] for b in bots]
    games = [(args.seed0 + i // 2, i) for i in range(args.games)]
    chunk = max(2, args.chunk - args.chunk % 2)
    jobs, tags = [], []
    for (i, a), (j, b) in itertools.combinations(enumerate(bots), 2):
        if args.only_vs and args.only_vs not in (a[0], b[0]):
            continue
        for k in range(0, len(games), chunk):
            jobs.append((a[1], b[1], a[2], b[2], games[k:k + chunk], DEFAULT_KEY, True))
            tags.append((i, j))
    wins = {}
    played = {}
    t0 = time.time()
    fh = open(args.log, "w") if args.log else None
    with mp.get_context("fork").Pool(args.workers) as pool:
        for (i, j), recs in zip(tags, pool.imap(run_chunk, jobs)):
            for r in recs:
                played[(i, j)] = played.get((i, j), 0) + 1
                wins[(i, j)] = wins.get((i, j), 0) + (r["winner"] == "a")
                wins[(j, i)] = wins.get((j, i), 0) + (r["winner"] == "b")
                if fh:
                    r["pair"] = [names[i], names[j]]
                    fh.write(json.dumps(r) + "\n")
                over = r["a"]["over"] is not None, r["b"]["over"] is not None
                if any(over):
                    print(f"  over clock: {names[i] if over[0] else ''} {names[j] if over[1] else ''}")
    if fh:
        fh.close()
    n = len(bots)
    rate = [[None] * n for _ in range(n)]
    for (i, j), m in played.items():
        rate[i][j] = wins[(i, j)] / m
        rate[j][i] = wins[(j, i)] / m
    w = max(len(x) for x in names) + 2
    print(f"\nwin rate of row vs column, {args.games} games per pair, seed0 {args.seed0}")
    print(" " * w + "".join(f"{x:>{w}s}" for x in names))
    for i in range(n):
        print(f"{names[i]:{w}s}" + "".join(
            f"{'-':>{w}s}" if rate[i][j] is None else f"{rate[i][j]:>{w}.3f}" for j in range(n)))
    print("\nranking (mean win rate; robustness = mean over the worse half of opponents)")
    rows = []
    for i in range(n):
        rs = sorted(r for r in rate[i] if r is not None)
        if not rs:
            continue
        half = rs[:max(1, (len(rs) + 1) // 2)]
        rows.append((sum(half) / len(half), sum(rs) / len(rs), names[i]))
    for rob, mean, name in sorted(rows, reverse=True):
        print(f"  {name:{w}s} robustness {rob:.3f}   mean {mean:.3f}")
    ci = 1.96 * (0.25 / args.games) ** 0.5
    print(f"(one pair's 95% interval is about +-{ci:.3f})   wall clock {time.time() - t0:.0f} s")


if __name__ == "__main__":
    sys.exit(main())
