"""Generate (features, outcome) pairs from self-play, to fit a value function V(s) ~ P(win | s).

    python -m mnm.tools.gen_data --games 10000 --workers 7 --out mnm/runs/data_f.npz

By default both seats are F (catanatron's ValueFunctionPlayer) with a small epsilon of random moves,
so the data also covers positions F itself would not reach. With --agent, seat A is our agent
(played through the same masked view as in the arena) and B is F: that is the next round of
approximate policy iteration.

Every position along the game is a candidate sample (the state BEFORE each action is the state
AFTER the previous one, which is what a 1-ply search evaluates). Each is kept with probability
--p, from both seats, labelled 1 if that seat went on to win.
"""
from catan_kit._patch import ensure_hash_seed

if __name__ == "__main__":
    ensure_hash_seed()

import argparse
import multiprocessing as mp
import os
import random
import sys
import time

import numpy as np

import catan_kit  # noqa: F401
from catanatron.game import Game
from catanatron.models.player import Color
from catanatron.players.value import ValueFunctionPlayer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "agent"))
import mnm_core as C  # noqa: E402


class Recorder:
    def __init__(self, p, rng):
        self.p, self.rng = p, rng

    def before(self, game):
        self.rows = []      # (features, color, turn)

    def step(self, game, action):
        st = game.state
        for color in st.colors:
            if self.rng.random() < self.p:
                self.rows.append((C.features(st, color), color, st.num_turns))

    def after(self, game):
        pass


def worker(job):
    seeds, p, eps, agent_path, params, opp_path, opp_params = job
    rng = random.Random(seeds[0] * 7919 + 1)
    X, y, g, t, who = [], [], [], [], []
    agent = opp = None
    if agent_path:
        from mnm.tools.arena import ArenaSeat, make_agent
        agent = make_agent(agent_path, "gen_agent", params)
        if opp_path:
            opp = make_agent(opp_path, "gen_opp", opp_params)
    for seed in seeds:
        if agent is not None:
            from mnm.tools.arena import ArenaSeat
            a = ArenaSeat(Color.RED, agent, clocked=True)
            a.begin_game(seed)
            if opp is not None:
                b = ArenaSeat(Color.BLUE, opp, clocked=True)
                b.begin_game(seed ^ 0xABCDEF)
            else:
                b = ValueFunctionPlayer(Color.BLUE, epsilon=eps)
            players = [a, b] if seed % 2 == 0 else [b, a]
        else:
            players = [ValueFunctionPlayer(Color.RED, epsilon=eps),
                       ValueFunctionPlayer(Color.BLUE, epsilon=eps)]
        random.seed(seed)
        game = Game(players, seed=seed)
        rec = Recorder(p, rng)
        winner = game.play(accumulators=[rec])
        if winner is None:
            continue
        for f, color, turn in rec.rows:
            X.append(f)
            y.append(1.0 if color == winner else 0.0)
            g.append(seed)
            t.append(turn)
            # the agent sits RED; in self-play (opp given) both seats count as the agent's
            who.append(1 if agent is not None and (color == Color.RED or opp is not None) else 0)
    return (np.asarray(X, np.float32), np.asarray(y, np.float32), np.asarray(g, np.int64),
            np.asarray(t, np.int32), np.asarray(who, np.int8))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=7000)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--seed0", type=int, default=100000)
    ap.add_argument("--p", type=float, default=0.15)
    ap.add_argument("--eps", type=float, default=0.02)
    ap.add_argument("--agent", default=None)
    ap.add_argument("--params", default=None)
    ap.add_argument("--opp", default=None, help="agent file for seat B (default: F)")
    ap.add_argument("--opp-params", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    import json
    params = json.loads(args.params) if args.params else None
    opp_params = json.loads(args.opp_params) if args.opp_params else None
    seeds = list(range(args.seed0, args.seed0 + args.games))
    per = 50
    jobs = [(seeds[i:i + per], args.p, args.eps, args.agent, params, args.opp, opp_params)
            for i in range(0, len(seeds), per)]
    t0 = time.time()
    parts = []
    with mp.get_context("fork").Pool(args.workers) as pool:
        for k, part in enumerate(pool.imap_unordered(worker, jobs)):
            parts.append(part)
            if (k + 1) % 10 == 0:
                print(f"  {(k + 1) * per} games, {sum(len(p[1]) for p in parts)} samples, "
                      f"{time.time() - t0:.0f} s", flush=True)
    X = np.concatenate([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    g = np.concatenate([p[2] for p in parts])
    t = np.concatenate([p[3] for p in parts])
    who = np.concatenate([p[4] for p in parts])
    np.savez_compressed(args.out, X=X, y=y, g=g, t=t, who=who, names=np.array(C.FEATURES))
    print(f"saved {len(y)} samples from {len(set(g.tolist()))} games to {args.out} "
          f"in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    sys.exit(main())
