"""Opening data for the main bot's middle game: the explored seat plays the rest of the game as v2.

    PYTHONPATH=. PYTHONHASHSEED=0 python mnm/bots/obot/ob_gen_v2.py --games 12000 --workers 2 \
        --out mnm/runs/ob_open_v2a.npz

Seat A is v2 (a frozen copy of mnm/agent/ in mnm/bots/obot/v2copy/, played through the arena's
ArenaSeat: masked view, CPU clock) and seat B is fast F. At each of A's opening settlements: with
probability --p-broad a uniform pick among the --k-broad best by F's criterion (broad coverage), with
probability --p-local a uniform pick among the --k-local best by the lookahead value (around the
current policy), otherwise v2's own pick. B explores with --p-opp among F's top --k-broad. At the
first roll both sides' OPEN_FEATURES are recorded; the label is whether A (v2) won.
"""
import argparse
import multiprocessing as mp
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import catan_kit  # noqa: F401,E402
from catanatron.game import Game  # noqa: E402
from catanatron.models.enums import ActionType, SETTLEMENT  # noqa: E402
from catanatron.models.player import Color  # noqa: E402
from mnm.tools.arena import ArenaSeat, make_agent  # noqa: E402

import ob_opening as O  # noqa: E402


class ExploreSeat(ArenaSeat):
    def __init__(self, color, agent, rng, p_broad, k_broad, p_local=0.0, k_local=5, opening=None,
                 clocked=True):
        super().__init__(color, agent, clocked=clocked)
        self.rng, self.p_broad, self.k_broad = rng, p_broad, k_broad
        self.p_local, self.k_local, self.opening = p_local, k_local, opening

    def decide(self, game, actions):
        st = game.state
        if (len(actions) > 1 and st.is_initial_build_phase
                and actions[0].action_type == ActionType.BUILD_SETTLEMENT):
            u = self.rng.random()
            bm = O.board_model(st)
            mine = list(st.buildings_by_color[self.color].get(SETTLEMENT, ()))
            if u < self.p_broad:
                pv = O.prod_of(bm, mine)
                ranked = sorted(actions, key=lambda a: (-O.f_score_vec(O.add(pv, bm.prod[a.value])),
                                                        a.value))
                return self.rng.choice(ranked[:self.k_broad])
            if u < self.p_broad + self.p_local and self.opening is not None:
                op = self.opening
                opp = st.colors[1 - st.color_to_index[self.color]]
                theirs = list(st.buildings_by_color[opp].get(SETTLEMENT, ()))
                avail = set(st.board.board_buildable_ids)
                first = st.colors[0] == self.color
                cand = {a.value: a for a in actions}
                ranked = sorted(op.prefilter(bm, cand, mine, avail),
                                key=lambda n: -op.value_of(bm, n, mine, theirs, avail, first))
                return cand[self.rng.choice(ranked[:self.k_local])]
        return super().decide(game, actions)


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
    seeds, cfg = job
    v2 = make_agent(cfg["v2"], "gen_v2_agent", None)
    opp = make_agent(cfg["opp"], "gen_opp_agent", None)
    rng = random.Random(seeds[0] * 31 + 11)
    opening = O.Opening({"open_mode": "lookahead", "open_score": "lin", "open_road": "f",
                         "open_weights": cfg["weights"]})
    rows = []
    for seed in seeds:
        a = ExploreSeat(Color.RED, v2, rng, cfg["p_broad"], cfg["k_broad"], cfg["p_local"],
                        cfg["k_local"], opening, clocked=True)
        b = ExploreSeat(Color.BLUE, opp, rng, cfg["p_opp"], cfg["k_broad"], clocked=False)
        a.begin_game(seed)
        b.begin_game(seed ^ 0xABCDEF)
        random.seed(seed)
        g = Game([a, b], seed=seed)
        snap = Snap()
        w = g.play(accumulators=[snap])
        if w is None or snap.rec is None:
            continue
        rows.append((snap.rec[Color.RED], snap.rec[Color.BLUE], 1.0 if w == Color.RED else 0.0,
                     1.0 if snap.first == Color.RED else 0.0, seed))
    return rows


def save(path, rows):
    np.savez(path, A=np.array([r[0] for r in rows], np.float32),
             B=np.array([r[1] for r in rows], np.float32),
             y=np.array([r[2] for r in rows], np.float32),
             first=np.array([r[3] for r in rows], np.float32),
             seed=np.array([r[4] for r in rows]), names=np.array(O.OPEN_FEATURES))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=12000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed0", type=int, default=11_000_000)
    ap.add_argument("--v2", default=os.path.join(HERE, "v2copy", "agent.py"))
    ap.add_argument("--opp", default="mnm/bots/fastf/agent.py")
    ap.add_argument("--weights", default="ob_open_weights2.json", help="for local exploration")
    ap.add_argument("--p-broad", type=float, default=0.5)
    ap.add_argument("--k-broad", type=int, default=10)
    ap.add_argument("--p-local", type=float, default=0.2)
    ap.add_argument("--k-local", type=int, default=5)
    ap.add_argument("--p-opp", type=float, default=0.3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = dict(v2=args.v2, opp=args.opp, weights=args.weights, p_broad=args.p_broad,
               k_broad=args.k_broad, p_local=args.p_local, k_local=args.k_local, p_opp=args.p_opp)
    seeds = list(range(args.seed0, args.seed0 + args.games))
    jobs = [(seeds[i:i + 50], cfg) for i in range(0, len(seeds), 50)]
    t0 = time.time()
    rows = []
    with mp.get_context("fork").Pool(args.workers) as pool:
        for k, part in enumerate(pool.imap_unordered(worker, jobs)):
            rows.extend(part)
            if (k + 1) % 10 == 0:
                print(f"  {len(rows)} games, v2 wins {np.mean([r[2] for r in rows]):.3f}  "
                      f"{time.time() - t0:.0f} s", flush=True)
                save(args.out, rows)
    save(args.out, rows)
    print(f"saved {len(rows)} games to {args.out} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
