"""Data for a learned opening score: games with randomized openings, then F-like play to the end.

    PYTHONPATH=. python mnm/bots/obot/ob_gen.py --games 8000 --workers 2 --out mnm/runs/ob_open1.npz

Both seats are obot with F's own opening (open_mode greedy_f) and F's value in the middle game. At
each opening settlement, with probability --explore the pick is uniform among the --topk best by
F's opening criterion instead of F's pick, so openings vary while staying sensible. At the first roll
each side's opening features (ob_opening.OPEN_FEATURES) are recorded; the label is who won.
"""
import argparse
import multiprocessing as mp
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import catan_kit  # noqa: F401,E402
from catan_kit.obs import Obs  # noqa: E402
from catanatron.game import Game  # noqa: E402
from catanatron.models.enums import ActionType, SETTLEMENT  # noqa: E402
from catanatron.models.player import Color, Player  # noqa: E402

import ob_opening as O  # noqa: E402
from agent import Agent  # noqa: E402


class Seat(Player):
    def __init__(self, color, agent, rng, explore, topk, opening=None):
        super().__init__(color)
        self.agent, self.rng, self.explore, self.topk = agent, rng, explore, topk
        self.opening = opening      # an ob_opening.Opening: rank picks by its lookahead value

    def decide(self, game, actions):
        if len(actions) == 1:
            return actions[0]
        st = game.state
        if st.is_initial_build_phase and actions[0].action_type == ActionType.BUILD_SETTLEMENT:
            bm = O.board_model(st)
            mine = list(st.buildings_by_color[self.color].get(SETTLEMENT, ()))
            if self.opening is not None:
                op = self.opening
                opp = st.colors[1 - st.color_to_index[self.color]]
                theirs = list(st.buildings_by_color[opp].get(SETTLEMENT, ()))
                avail = set(st.board.board_buildable_ids)
                first = st.colors[0] == self.color
                cand = {a.value: a for a in actions}
                ranked = sorted(op.prefilter(bm, cand, mine, avail),
                                key=lambda n: -op.value_of(bm, n, mine, theirs, avail, first))
                ranked = [cand[n] for n in ranked]
                if self.rng.random() < self.explore:
                    return self.rng.choice(ranked[:self.topk])
                return ranked[0]
            if self.rng.random() < self.explore:
                pv = O.prod_of(bm, mine)
                ranked = sorted(actions, key=lambda a: -O.f_score_vec(O.add(pv, bm.prod[a.value])))
                return self.rng.choice(ranked[:self.topk])
        return actions[self.agent.decide(Obs(game, self.color), actions)]


class Snap:
    def before(self, game):
        self.rec = None

    def step(self, game, action):
        st = game.state
        if self.rec is None and not st.is_initial_build_phase:
            bm = O.board_model(st)
            avail = set(st.board.board_buildable_ids)
            self.rec = {c: O.side_features(bm, list(st.buildings_by_color[c][SETTLEMENT]), avail)
                        for c in st.colors}
            self.first = st.colors[0]

    def after(self, game):
        pass


def worker(job):
    seeds, explore, topk, lin_red, weights = job
    rng = random.Random(seeds[0] * 31 + 7)
    agent = Agent({"open_mode": "greedy_f", "open_road": "f"})      # F's opening and F's roads
    opening = O.Opening({"open_mode": "lookahead", "open_score": "lin", "open_road": "f",
                         "open_weights": weights}) if lin_red else None
    rows = []
    for seed in seeds:
        players = [Seat(Color.RED, agent, rng, explore if not lin_red else 0.4,
                        topk if not lin_red else 5, opening),
                   Seat(Color.BLUE, agent, rng, explore, topk)]
        random.seed(seed)
        g = Game(players, seed=seed)
        snap = Snap()
        w = g.play(accumulators=[snap])
        if w is None or snap.rec is None:
            continue
        a, b = snap.first, [c for c in g.state.colors if c != snap.first][0]
        rows.append((snap.rec[a], snap.rec[b], 1.0 if w == a else 0.0, seed))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=8000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed0", type=int, default=7_000_000)
    ap.add_argument("--explore", type=float, default=0.6)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--lin-red", action="store_true",
                    help="RED opens with the learned lookahead (explore 0.4 among its top 5)")
    ap.add_argument("--weights", default="ob_open_weights.json", help="RED's opening weights")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    seeds = list(range(args.seed0, args.seed0 + args.games))
    jobs = [(seeds[i:i + 100], args.explore, args.topk, args.lin_red, args.weights)
            for i in range(0, len(seeds), 100)]
    t0 = time.time()
    rows = []
    with mp.get_context("fork").Pool(args.workers) as pool:
        for k, part in enumerate(pool.imap_unordered(worker, jobs)):
            rows.extend(part)
            if (k + 1) % 5 == 0:
                print(f"  {len(rows)} games  {time.time() - t0:.0f} s", flush=True)
                np.savez(args.out, A=np.array([r[0] for r in rows], np.float32),
                         B=np.array([r[1] for r in rows], np.float32),
                         y=np.array([r[2] for r in rows], np.float32),
                         seed=np.array([r[3] for r in rows]), names=np.array(O.OPEN_FEATURES))
    np.savez(args.out, A=np.array([r[0] for r in rows], np.float32),
             B=np.array([r[1] for r in rows], np.float32), y=np.array([r[2] for r in rows], np.float32),
             seed=np.array([r[3] for r in rows]), names=np.array(O.OPEN_FEATURES))
    print(f"saved {len(rows)} games to {args.out} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
