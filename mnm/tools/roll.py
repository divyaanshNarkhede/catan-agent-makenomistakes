"""Rollout-labelled successor states: Monte Carlo values for the very positions a 1-ply search compares.

    python mnm/tools/roll.py --games 300 --params '{"mix": ...}' --workers 8 --out mnm/runs/roll_m1.npz

vbot's vb_roll.py (mnm/bots/vbot) on the main agent, with its params (--params) and an opponent pool
that includes the agent itself (self-play), so the labels follow the current champion's play.

Outcome-labelled data only covers positions the data's policies chose to enter; the 1-ply argmax
also scores the successors of every action it rejects, and that is where the model's errors live.
Here v2 (mnm/agent) plays opponents from the pool on the real game; at a fraction --q of v2's turn
decisions, each candidate action's successor (one sampled outcome for random actions) is played
out --m times to the end by v2 and the same opponent, and its features are saved with the mean
outcome as a soft label, grouped by decision (dec) so a ranking loss can compare actions.
Knights, Road Building and the roll are skipped: the agent values those by a lookahead, not by the
successor itself. Rollouts see the true game (labels, like outcome labels, are allowed to).
"""
import argparse
import multiprocessing as mp
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "mnm", "agent"))

import numpy as np  # noqa: E402

import catan_kit  # noqa: E402,F401
from catan_kit.obs import Obs  # noqa: E402
from catanatron.game import Game  # noqa: E402
from catanatron.models.actions import generate_playable_actions  # noqa: E402
from catanatron.models.enums import ActionType  # noqa: E402
from catanatron.models.player import Color, Player  # noqa: E402
from mnm.tools.arena import make_agent  # noqa: E402
import mnm_core as V  # noqa: E402
import json  # noqa: E402

SKIP = {ActionType.PLAY_KNIGHT_CARD, ActionType.PLAY_ROAD_BUILDING, ActionType.ROLL}
# "self" is the agent with its own params (filled in by main); seed % len picks the opponent.
OPPONENTS = [("self", "mnm/agent/agent.py", None),
             ("fastf", "mnm/bots/fastf/agent.py", None),
             ("self2", "mnm/agent/agent.py", None),
             ("lvsb", "mnm/agent/agent.py", {"weights": "mnm_value_lvsb.json"}),
             ("rulebot", "submissions/v0-rulebot/agent.py", None),
             ("rr3", "mnm/agent/agent.py", {"weights": "mnm_value_rr3.json"})]


class Direct(Player):
    """An Agent playing the real game directly (no mask, no clock), for drivers and rollouts."""

    def __init__(self, color, agent):
        super().__init__(color)
        self.agent = agent

    def decide(self, game, actions):
        if len(actions) == 1:
            return actions[0]
        obs = Obs(game, self.color)
        obs.cpu_left = None
        return actions[self.agent.decide(obs, actions)]


def play_out(game, state):
    g = game.copy()
    g.state = state
    g.playable_actions = generate_playable_actions(state)
    while g.winning_color() is None and g.state.num_turns < 600:
        g.play_tick()
    return g.winning_color()


def worker(job):
    seeds, q, m, cap, params = job
    rng = random.Random(seeds[0] * 977 + 3)
    v2 = make_agent(os.path.join(ROOT, "mnm/agent/agent.py"), "vbroll_v2", params)
    opps = {name: make_agent(os.path.join(ROOT, path), f"vbroll_{name}",
                             params if name.startswith("self") else p)
            for name, path, p in OPPONENTS}
    X, y, dec, opp_id = [], [], [], []
    ndec = 0
    for seed in seeds:
        oi = seed % len(OPPONENTS)
        oname = OPPONENTS[oi][0]
        me = Direct(Color.RED, v2)
        op = Direct(Color.BLUE, opps[oname])
        random.seed(seed)
        game = Game([me, op], seed=seed)
        while game.winning_color() is None and game.state.num_turns < 600:
            st = game.state
            acts = game.playable_actions
            if (st.current_color() == Color.RED and not st.is_initial_build_phase
                    and len(acts) > 1 and rng.random() < q):
                v2.vps_to_win = game.vps_to_win
                v2.deadline_tight = False
                cand = [a for a in acts if a.action_type not in SKIP]
                if len(cand) > 1:
                    if len(cand) > cap:          # the search's top choices, plus random others
                        ranked = sorted(cand, key=lambda a: -v2.action_value(st, Color.RED, a))
                        rest = ranked[cap // 2:]
                        cand = ranked[:cap // 2] + rng.sample(rest, min(len(rest), cap - cap // 2))
                    ndec += 1
                    d = seed * 10_000 + ndec
                    for a in cand:
                        outs = V.outcomes(st, a, Color.RED)
                        r, acc, s = rng.random(), 0.0, outs[-1][1]
                        for p, so in outs:
                            acc += p
                            if r <= acc:
                                s = so
                                break
                        f = V.features(s, Color.RED)
                        wins = 0
                        state_rng = random.getstate()
                        for _ in range(m):
                            wins += play_out(game, V.copy_state(s)) == Color.RED
                        random.setstate(state_rng)   # the real game's dice are not disturbed
                        X.append(f)
                        y.append(wins / m)
                        dec.append(d)
                        opp_id.append(oi)
            game.play_tick()
    return (np.asarray(X, np.float32), np.asarray(y, np.float32), np.asarray(dec, np.int64),
            np.asarray(opp_id, np.int8))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=300)
    ap.add_argument("--q", type=float, default=0.15)
    ap.add_argument("--m", type=int, default=3)
    ap.add_argument("--cap", type=int, default=6)
    ap.add_argument("--seed0", type=int, default=8_100_000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--params", default=None, help="JSON params of the main agent")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    seeds = list(range(args.seed0, args.seed0 + args.games))
    params = json.loads(args.params) if args.params else None
    jobs = [(seeds[i:i + 5], args.q, args.m, args.cap, params) for i in range(0, len(seeds), 5)]
    t0 = time.time()
    parts = []
    with mp.get_context("fork").Pool(args.workers) as pool:
        for k, part in enumerate(pool.imap_unordered(worker, jobs)):
            parts.append(part)
            n = sum(len(x[1]) for x in parts)
            print(f"  {(k + 1) * 5} games, {n} labelled successors, {time.time() - t0:.0f} s", flush=True)
            np.savez_compressed(args.out, X=np.concatenate([x[0] for x in parts]),
                                y=np.concatenate([x[1] for x in parts]),
                                dec=np.concatenate([x[2] for x in parts]),
                                opp=np.concatenate([x[3] for x in parts]),
                                names=np.array(V.FEATURES))
    print(f"saved {sum(len(x[1]) for x in parts)} samples to {args.out} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    from catan_kit._patch import ensure_hash_seed
    ensure_hash_seed()
    sys.exit(main())
