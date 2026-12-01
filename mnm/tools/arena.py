"""Fast parallel arena with per-game logging, for finding where an agent wins and loses.

    python -m mnm.tools.arena --a mnm/agent/agent.py --b examples/f_agent.py --games 400 \
        --workers 7 --log mnm/runs/v1_vs_f.jsonl

NOT the official harness (catan_kit.evaluate is the reference, and the only source of timing truth).
Both agents run inside one worker process, so there is no pickling and no process isolation. Each
agent still receives exactly what the harness would give it: a masked copy of the game, an Obs, and a
CPU clock (300 ms + 12.5 ms per decision, at most 1.5 s, random moves once spent). Each agent keeps
its own `random` stream, so a search that executes random moves cannot shift the dice.

Boards, seats and dice follow catan_kit.match.play_game: board seed s = seed0 + i // 2, and both
games of a board share the dice. With the same --seed0 and --key two runs play the same games.

Every game is one JSON line in --log: winner, length, who sat first, and for each side how its points
were made (settlements, cities, longest road, largest army, VP cards), opening production, the VP
trajectory by turn, action counts, robber and discard stats, and CPU per decision type.
"""
from catan_kit._patch import ensure_hash_seed

if __name__ == "__main__":
    ensure_hash_seed()

import argparse
import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
import random
import sys
import time
import traceback
from collections import Counter, defaultdict

import catan_kit  # noqa: F401  determinism patch
from catan_kit.match import COLORS, DEFAULT_KEY, dice_seed
from catan_kit.obs import Obs, masked_copy
from catanatron.game import Game
from catanatron.models.enums import ActionType, RESOURCES, SETTLEMENT, CITY
from catanatron.models.player import Player, RandomPlayer
from catanatron.features import build_production_features

CPU_BASE_S, CPU_PER_DECISION_S, CPU_MAX_S = 0.300, 0.0125, 1.5
_PROD = build_production_features(True)


def load_agent_class(path, modname):
    path = os.path.abspath(path)
    folder = os.path.dirname(path)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    spec = importlib.util.spec_from_file_location(modname, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Agent


def make_agent(path, modname, params):
    cls = load_agent_class(path, modname)
    return cls(params=params) if params else cls()


def prompt_name(game, actions):
    """A short label for the kind of decision, used to break CPU down by decision type."""
    st = game.state
    if st.is_initial_build_phase:
        return "init_settle" if actions[0].action_type == ActionType.BUILD_SETTLEMENT else "init_road"
    t = actions[0].action_type
    if t == ActionType.DISCARD_RESOURCE:
        return "discard"
    if t == ActionType.MOVE_ROBBER:
        return "robber"
    if st.is_road_building:
        return "free_road"
    types = {a.action_type for a in actions}
    if ActionType.ROLL in types:
        return "pre_roll"
    return "turn"


class ArenaSeat(Player):
    """Plays one agent under the harness's rules: masked view, CPU clock, random fallback."""

    def __init__(self, color, agent, clocked=True, overhead_s=0.0007):
        super().__init__(color)
        self.agent = agent
        self.clocked = clocked
        self.overhead_s = overhead_s  # receiving the pickled observation costs this in the real harness

    def begin_game(self, seed):
        self.fallback = random.Random(seed)
        self.mask_rng = random.Random(seed ^ 0x5EED)
        agent_seed = int.from_bytes(hashlib.sha256(f"agent:{seed}".encode()).digest()[:8], "big")
        self.rstate = random.Random(agent_seed).getstate()
        self.used = 0.0
        self.calls = self.errors = self.random_moves = 0
        self.over = None
        self.max_decision = 0.0
        self.by_prompt = defaultdict(lambda: [0, 0.0, 0.0])  # count, total s, max s
        self.first_error = None

    def _random(self, actions):
        self.random_moves += 1
        return self.fallback.choice(actions)

    def decide(self, game, playable_actions):
        actions = list(playable_actions)
        if len(actions) == 1:
            return actions[0]
        if self.over:
            return self._random(actions)
        allow = min(CPU_BASE_S + (self.calls + 1) * CPU_PER_DECISION_S, CPU_MAX_S)
        if self.clocked and self.used > allow:
            self.over = "cpu"
            return self._random(actions)
        view = masked_copy(game, self.color, self.mask_rng)
        view.state.players = [RandomPlayer(c) for c in view.state.colors]
        view.seed = 0
        self.calls += 1
        label = prompt_name(game, actions)
        outer = random.getstate()
        random.setstate(self.rstate)
        t0 = time.process_time()
        idx, err = None, None
        try:
            obs = Obs(view, self.color)
            obs.cpu_left = (allow - self.used) if self.clocked else None
            idx = self.agent.decide(obs, actions)
        except Exception:
            err = traceback.format_exc(limit=6)
        dt = time.process_time() - t0 + self.overhead_s
        self.rstate = random.getstate()
        random.setstate(outer)
        self.used += dt
        rec = self.by_prompt[label]
        rec[0] += 1
        rec[1] += dt
        rec[2] = max(rec[2], dt)
        self.max_decision = max(self.max_decision, dt)
        if self.clocked and self.used > allow:
            self.over = "cpu"
            return self._random(actions)
        if err is not None or type(idx) is not int or not 0 <= idx < len(actions):
            self.errors += 1
            if self.first_error is None:
                self.first_error = err or f"bad index {idx!r} of {len(actions)}"
            return self._random(actions)
        return actions[idx]

    def record(self):
        return dict(cpu_s=round(self.used, 5), decisions=self.calls, over=self.over,
                    random_moves=self.random_moves, errors=self.errors,
                    max_decision_ms=round(self.max_decision * 1000, 2),
                    by_prompt={k: [v[0], round(v[1] * 1000, 2), round(v[2] * 1000, 2)]
                               for k, v in self.by_prompt.items()},
                    first_error=self.first_error)


def production_by_resource(game, color):
    f = _PROD(game, color)
    return {r: round(f[f"EFFECTIVE_P0_{r}_PRODUCTION"], 4) for r in RESOURCES}


def player_summary(game, color):
    st = game.state
    k = f"P{st.color_to_index[color]}"
    ps = st.player_state
    b = st.buildings_by_color[color]
    return dict(
        vp=ps[f"{k}_ACTUAL_VICTORY_POINTS"], public_vp=ps[f"{k}_VICTORY_POINTS"],
        settlements=len(b[SETTLEMENT]), cities=len(b[CITY]), roads=15 - ps[f"{k}_ROADS_AVAILABLE"],
        road_len=ps[f"{k}_LONGEST_ROAD_LENGTH"], has_road=bool(ps[f"{k}_HAS_ROAD"]),
        has_army=bool(ps[f"{k}_HAS_ARMY"]), knights=ps[f"{k}_PLAYED_KNIGHT"],
        vp_cards=ps[f"{k}_VICTORY_POINT_IN_HAND"],
        devs_in_hand=sum(ps[f"{k}_{d}_IN_HAND"] for d in
                         ("KNIGHT", "VICTORY_POINT", "ROAD_BUILDING", "YEAR_OF_PLENTY", "MONOPOLY")),
        cards_in_hand=sum(ps[f"{k}_{r}_IN_HAND"] for r in RESOURCES),
        played={d: ps[f"{k}_PLAYED_{d}"] for d in ("KNIGHT", "ROAD_BUILDING", "YEAR_OF_PLENTY",
                                                   "MONOPOLY")},
        production=production_by_resource(game, color),
    )


class GameLogger:
    """catanatron accumulator: snapshots after the opening, VP by turn, and action statistics."""

    def __init__(self, colors_to_side):
        self.side = colors_to_side  # Color -> "a" / "b"

    def before(self, game):
        self.opening = None
        self.vp_track = []
        self.counts = {s: Counter() for s in ("a", "b")}

    def step(self, game, action):
        st = game.state
        if self.opening is None and not st.is_initial_build_phase:
            self.opening = {self.side[c]: dict(production=production_by_resource(game, c),
                                               nodes=list(st.buildings_by_color[c][SETTLEMENT]))
                            for c in st.colors}
        side = self.side[action.color]
        t = action.action_type
        self.counts[side][t.name] += 1
        if t == ActionType.MOVE_ROBBER and action.value[1] is not None:
            self.counts[self.side[action.value[1]]]["robbed"] += 1
        if t == ActionType.END_TURN:
            vps = {self.side[c]: st.player_state[f"P{i}_ACTUAL_VICTORY_POINTS"]
                   for i, c in enumerate(st.colors)}
            self.vp_track.append((vps["a"], vps["b"]))

    def after(self, game):
        sevens = Counter()
        for rec in game.state.action_records:
            if rec.action.action_type == ActionType.ROLL and sum(rec.action.value) == 7:
                sevens[self.side[rec.action.color]] += 1
        self.sevens = dict(sevens)


def play_one(seat_a, seat_b, board_seed, game_index, key, vps=10):
    swap = game_index % 2 == 1
    seat_a.color = COLORS[1] if swap else COLORS[0]
    seat_b.color = COLORS[0] if swap else COLORS[1]
    order = [seat_b, seat_a] if swap else [seat_a, seat_b]
    random.seed(board_seed)
    game = Game(order, seed=board_seed, vps_to_win=vps)
    random.seed(dice_seed(board_seed, game_index // 2, key))
    s = (board_seed * 1_000_003 + game_index) & 0xFFFFFFFF
    seat_a.begin_game(s)
    seat_b.begin_game(s ^ 0xABCDEF)
    log = GameLogger({seat_a.color: "a", seat_b.color: "b"})
    winner = game.play(accumulators=[log])
    st = game.state
    return dict(
        game=game_index, board_seed=board_seed,
        a_first=st.colors[0] == seat_a.color,
        winner=None if winner is None else ("a" if winner == seat_a.color else "b"),
        turns=st.num_turns,
        a=dict(**player_summary(game, seat_a.color), **seat_a.record(),
               actions=dict(log.counts["a"])),
        b=dict(**player_summary(game, seat_b.color), **seat_b.record(),
               actions=dict(log.counts["b"])),
        opening=log.opening, vp_track=log.vp_track, sevens=log.sevens,
    )


def run_chunk(job):
    path_a, path_b, params_a, params_b, pairs, key, clocked = job
    agent_a = make_agent(path_a, "arena_agent_a", params_a)
    agent_b = make_agent(path_b, "arena_agent_b", params_b)
    seat_a = ArenaSeat(COLORS[0], agent_a, clocked=clocked)
    seat_b = ArenaSeat(COLORS[1], agent_b, clocked=clocked)
    out = []
    for board_seed, gi in pairs:
        out.append(play_one(seat_a, seat_b, board_seed, gi, key))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--a-params", default=None, help="JSON dict passed to A's Agent(params=...)")
    p.add_argument("--b-params", default=None, help="JSON dict passed to B's Agent(params=...)")
    p.add_argument("--games", type=int, default=200)
    p.add_argument("--seed0", type=int, default=990000)
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--chunk", type=int, default=10, help="games per worker task (even number)")
    p.add_argument("--key", default=None, help="dice key; default is the kit's public key")
    p.add_argument("--no-clock", action="store_true")
    p.add_argument("--log", default=None)
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)

    key = args.key.encode() if args.key else DEFAULT_KEY
    pa = json.loads(args.a_params) if args.a_params else None
    pb = json.loads(args.b_params) if args.b_params else None
    games = [(args.seed0 + i // 2, i) for i in range(args.games)]
    chunk = max(2, args.chunk - args.chunk % 2)
    jobs = [(args.a, args.b, pa, pb, games[i:i + chunk], key, not args.no_clock)
            for i in range(0, len(games), chunk)]
    t0 = time.time()
    records = []
    fh = open(args.log, "w") if args.log else None
    ctx = mp.get_context("fork")
    with ctx.Pool(args.workers) as pool:
        for recs in pool.imap_unordered(run_chunk, jobs):
            records.extend(recs)
            if fh:
                for r in recs:
                    fh.write(json.dumps(r) + "\n")
                fh.flush()
            if not args.quiet:
                w = sum(r["winner"] == "a" for r in records)
                print(f"  {len(records):5d}/{len(games)} games  A wins {w / len(records):.3f}  "
                      f"{time.time() - t0:6.0f} s", flush=True)
    if fh:
        fh.close()
    from mnm.tools.summarize import summarize
    print(f"A = {args.a} {args.a_params or ''}\nB = {args.b} {args.b_params or ''}")
    summarize(records)
    print(f"wall clock {time.time() - t0:.0f} s")


if __name__ == "__main__":
    sys.exit(main())
