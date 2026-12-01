"""League data for vbot: positions from games between many different bots, labelled by outcome.

    python mnm/bots/vbot/vb_gen.py --pool mnm/bots/vbot/vb_pool.json --games-per-pair 400 \
        --workers 2 --out mnm/runs/vb_league1.npz

Every pair of pool bots (and each bot against itself if --mirror) plays boards seed0 + k // 2 with
seats swapped within a board, through mnm.tools.arena's ArenaSeat (masked view, CPU clock). Each
position is kept with probability --p from both seats; features are vb_core.features (the 74 of
the main agent plus vbot's extras), labelled 1 if that seat went on to win. bot_me / bot_op record
which pool bots sat in the two seats.
"""
import argparse
import itertools
import json
import multiprocessing as mp
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import catan_kit  # noqa: E402,F401
from catan_kit.match import COLORS, DEFAULT_KEY, dice_seed  # noqa: E402
from catanatron.game import Game  # noqa: E402
from mnm.tools.arena import ArenaSeat, make_agent  # noqa: E402
import vb_core as V  # noqa: E402

_AGENTS = {}


def agent(pool, k):
    if k not in _AGENTS:
        b = pool[k]
        _AGENTS[k] = make_agent(os.path.join(ROOT, b["path"]), f"vbgen_{b['name']}", b.get("params"))
    return _AGENTS[k]


class Recorder:
    def __init__(self, p, rng):
        self.p, self.rng = p, rng

    def before(self, game):
        self.rows = []

    def step(self, game, action):
        st = game.state
        for color in st.colors:
            if self.rng.random() < self.p:
                self.rows.append((V.features(st, color), color, st.num_turns))

    def after(self, game):
        pass


def worker(job):
    pool, i, j, games, p = job
    rng = random.Random(games[0][0] * 31 + i * 7 + j)
    seat_i = ArenaSeat(COLORS[0], agent(pool, i), clocked=True)
    seat_j = ArenaSeat(COLORS[1], agent(pool, j), clocked=True)
    X, y, g, t, bm, bo = [], [], [], [], [], []
    for board_seed, gi in games:
        swap = gi % 2 == 1
        seat_i.color = COLORS[1] if swap else COLORS[0]
        seat_j.color = COLORS[0] if swap else COLORS[1]
        order = [seat_j, seat_i] if swap else [seat_i, seat_j]
        random.seed(board_seed)
        game = Game(order, seed=board_seed)
        random.seed(dice_seed(board_seed, gi // 2, DEFAULT_KEY))
        s = (board_seed * 1_000_003 + gi) & 0xFFFFFFFF
        seat_i.begin_game(s)
        seat_j.begin_game(s ^ 0xABCDEF)
        rec = Recorder(p, rng)
        winner = game.play(accumulators=[rec])
        if winner is None:
            continue
        for f, color, turn in rec.rows:
            X.append(f)
            y.append(1.0 if color == winner else 0.0)
            g.append(board_seed * 100 + gi % 2)
            t.append(turn)
            mine = i if color == seat_i.color else j
            bm.append(mine)
            bo.append(j if mine == i else i)
    return (np.asarray(X, np.float32), np.asarray(y, np.float32), np.asarray(g, np.int64),
            np.asarray(t, np.int32), np.asarray(bm, np.int8), np.asarray(bo, np.int8))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--games-per-pair", type=int, default=400)
    ap.add_argument("--mirror", action="store_true", help="also play each bot against itself")
    ap.add_argument("--p", type=float, default=0.15)
    ap.add_argument("--seed0", type=int, default=7_000_000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    with open(args.pool) as fh:
        pool = json.load(fh)
    pairs = list(itertools.combinations(range(len(pool)), 2))
    if args.mirror:
        pairs += [(k, k) for k in range(len(pool))]
    jobs = []
    for q, (i, j) in enumerate(pairs):
        games = [(args.seed0 + q * 10_000 + k // 2, k) for k in range(args.games_per_pair)]
        for c in range(0, len(games), 20):
            jobs.append((pool, i, j, games[c:c + 20], args.p))
    random.Random(0).shuffle(jobs)          # mix slow and fast pairs across workers
    t0 = time.time()
    parts = []
    with mp.get_context("fork").Pool(args.workers) as mpool:
        for k, part in enumerate(mpool.imap_unordered(worker, jobs)):
            parts.append(part)
            if (k + 1) % 10 == 0:
                print(f"  {k + 1}/{len(jobs)} chunks, {sum(len(x[1]) for x in parts)} samples, "
                      f"{time.time() - t0:.0f} s", flush=True)
    out = {name: np.concatenate([x[c] for x in parts]) for c, name in
           enumerate(["X", "y", "g", "t", "bot_me", "bot_op"])}
    np.savez_compressed(args.out, names=np.array(V.FEATURES),
                        pool=np.array([b["name"] for b in pool]), **out)
    print(f"saved {len(out['y'])} samples to {args.out} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    from catan_kit._patch import ensure_hash_seed
    ensure_hash_seed()
    sys.exit(main())
