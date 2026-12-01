"""sbot: search under the CPU clock, with F's value (or any value) at the leaves.

The decision that matters most in a turn is which SEQUENCE of actions to take before END_TURN:
F looks one action ahead, so it misses a maritime trade that only pays off through the build it
enables, or a Year of Plenty that completes a city. sbot searches our own turn: from the position
after each legal action it searches the actions still available this turn (depth-limited, with
a transposition table, pruned to trades that fill a shortfall and the best few roads), and scores
an action by the best position reachable before the turn ends. Random results are enumerated
(steals by the victim's hand, development cards by the unseen pile). Iterative deepening keeps
every decision inside a budget computed from obs.cpu_left.

What we measured (RESULTS.md): depth helps only as far as the leaf value is right. With F's value
depth 3 changes the play (half the discards, longest road in 60% of games) but not the win rate
(+0.4 +-3.0 points over 1000 fresh paired games). With the learned value, depth 2-3 LOSES 5-7
points to 1-ply: the search chains trades into roads, which the model over-rates. Barring road
chains removes the loss but adds nothing. So the defaults are the learned value at depth 1.

Plug in another value: Agent(params={"value": "lv", "weights": "<json>", "w": {...}}) loads a
linear P(win) model in the format of mnm.tools.train (sb_core must carry the same feature list:
re-copy mnm/agent/mnm_core.py if it changed), or set agent.value = fn(state, me) -> float, the
value from `me`'s seat, higher is better. "value": "f" with "depth": 3 is the F-value search.
"""
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sb_core as C  # noqa: E402
from catanatron.models.actions import generate_playable_actions  # noqa: E402
from catanatron.models.enums import (  # noqa: E402
    CITY, ROAD, SETTLEMENT, Action, ActionPrompt, ActionType)

HERE = os.path.dirname(os.path.abspath(__file__))

DEFAULTS = {
    "value": "lv",            # "lv": linear P(win) model from "weights"; "f": F's value function
    "weights": "sb_value_lv2a.json",
    "w": {"disc_me": -0.15},  # lv only: hand-set logit weights (the main agent's discard fix)
    # How a point where the search stops is scored. "mid": the position as it is (old f runs).
    # "end": as if we ended the turn there. "proper": an explicit END_TURN is scored after
    # END_TURN, a depth-limit horizon as the mid-turn position (at depth 1 this is exactly the
    # main agent's 1-ply). auto: "mid" for f, "proper" for lv.
    "stop_mode": "auto",
    "expand_forced": "auto",  # expand robber / free-road prompts even at the horizon (auto: lv)
    "win_check": "auto",      # a leaf where we hold 10 actual VP scores as a win (auto: lv)
    "depth": 1,               # own actions searched per decision, the root action included
    "root_k": None,           # past depth 1, deepen only the best root_k root actions
    "road_k": 3,              # roads kept at an interior node, best by 1-ply value
    "robber_k": 3,            # robber placements kept at an interior node
    "trade_filter": True,     # interior nodes: only trades that fill a shortfall of a build
    "inner_roads": True,      # paid roads at interior nodes (False: roads only as root actions)
    "trade_for_roads": True,  # a road's shortfall makes a trade relevant (False: VP builds, devs)
    "dev_outcomes": "auto",   # "expect" over card types, "single", or "auto" (single for "f")
    "leaf_end_turn": "auto",  # score a stopping point after END_TURN (auto: only for "lv")
    "discard_search": True,   # choose the whole discard set, not one card at a time
    "discard_max": 4,         # ... when at most this many cards must go; else greedy per card
    "reserve_s": 0.08,        # never plan into the last this-much of the clock
    "per_decision_s": 0.010,  # budget = per_decision + spend_frac * (cpu_left - reserve)
    "spend_frac": 0.15,
    "max_decision_s": 0.080,
    "seven_risk": False,      # turn-ending leaves: expected loss to a 7 before we can spend (b)
    "p_seven": 1 - (5 / 6) ** 2,
}

COSTS = ((0, 0, 0, 2, 3), (1, 1, 1, 1, 0), (1, 1, 0, 0, 0), (0, 0, 1, 1, 1))  # city settle road dev


class Timeout(Exception):
    pass


class LinearValue:
    """The main agent's P(win) model (mnm/agent/agent.py), copied so module names stay unique."""

    def __init__(self, path, overrides=None):
        with open(path) as fh:
            d = json.load(fh)
        assert C.FEATURES[:len(d["features"])] == d["features"], "weights fit other features"
        self.w = [w / s for w, s in zip(d["coef"], d["sd"])]
        self.b = d["intercept"] - sum(w * m for w, m in zip(self.w, d["mu"]))
        # Hand-set weights in raw feature units (logit per unit); the intercept moves so that the
        # mean position keeps its value.
        for name, w in (overrides or {}).items():
            i = d["features"].index(name)
            self.b += (self.w[i] - w) * d["mu"][i]
            self.w[i] = w

    def __call__(self, state, me):
        z = self.b
        for w, x in zip(self.w, C.features(state, me)):
            z += w * x
        z = max(-30.0, min(30.0, z))
        return 1.0 / (1.0 + math.exp(-z))


def _f_value(state, me):
    return C.f_value(state, me)


class Agent:
    def __init__(self, params=None):
        self.p = dict(DEFAULTS)
        self.p.update(params or {})
        if self.p["value"] == "lv":
            self.value = LinearValue(os.path.join(HERE, self.p["weights"]), self.p.get("w"))
        else:
            self.value = _f_value
        is_f = self.p["value"] == "f"
        self.single_dev = (self.p["dev_outcomes"] == "single"
                           or (self.p["dev_outcomes"] == "auto" and is_f))
        mode = self.p["stop_mode"]
        if mode == "auto":
            # old switch, kept so earlier run params replay: leaf_end_turn true meant "end"
            mode = ("end" if self.p["leaf_end_turn"] is True else
                    "mid" if is_f or self.p["leaf_end_turn"] is False else "proper")
        self.stop_mode = mode
        self.expand_forced = (self.p["expand_forced"] is True
                              or (self.p["expand_forced"] == "auto" and not is_f))
        self.win_check = (self.p["win_check"] is True
                          or (self.p["win_check"] == "auto" and not is_f))
        self.win_value = 1e18 if is_f else 1.0
        self.vps_to_win = 10
        self.timed = False
        self.stats = {"nodes": 0, "depth_done": [0] * 8, "decisions": 0}

    # ------------------------------------------------------------------ clock
    def budget(self, cpu_left):
        if cpu_left is None:
            return self.p["max_decision_s"]
        spare = cpu_left - self.p["reserve_s"]
        if spare <= 0:
            return 0.0
        return min(self.p["per_decision_s"] + self.p["spend_frac"] * spare,
                   self.p["max_decision_s"])

    def tick(self):
        self.nodes += 1
        if self.timed and self.nodes & 15 == 0 and time.process_time() > self.t_end:
            raise Timeout

    # ------------------------------------------------------------------ entry point
    def decide(self, obs, playable_actions):
        state = obs._game.state
        self.me = me = obs.me
        self.idx = state.color_to_index[me]
        self.k = f"P{self.idx}_"
        self.vps_to_win = obs._game.vps_to_win
        self.nodes = 0
        self.timed = False
        self.stats["decisions"] += 1
        actions = playable_actions
        t0 = time.process_time()
        self.t_end = t0 + self.budget(obs.cpu_left)
        types = {a.action_type for a in actions}

        if state.is_initial_build_phase:
            return self.one_ply(state, actions)
        if ActionType.ROLL in types:
            return self.pre_roll(state, actions)
        if ActionType.DISCARD_RESOURCE in types and self.p["discard_search"]:
            return self.discard(state, actions)
        return self.deepen(state, actions)

    # ------------------------------------------------------------------ helpers
    def outs(self, s, a):
        if a.action_type == ActionType.BUY_DEVELOPMENT_CARD and self.single_dev:
            return [(1.0, C.after(s, a))]
        return C.outcomes(s, a, self.me)

    def val(self, s):
        """The value from OUR seat (also after END_TURN, when it is the opponent's move: the
        features say whose move it is). A position where we already hold the winning points is a
        win, whatever the model says."""
        if self.win_check and s.player_state[self.k + "ACTUAL_VICTORY_POINTS"] >= self.vps_to_win:
            return self.win_value
        return self.value(s, self.me)

    def leaf(self, s):
        """Score a point where our turn ends. In stop_mode "end" a mid-turn position counts as
        'end the turn here' and is scored after END_TURN; with seven_risk it also pays for the
        cards a 7 would take before we can spend them."""
        me = self.me
        mine = s.colors[s.current_player_index] == me
        ends_turn = ((mine and s.current_prompt == ActionPrompt.PLAY_TURN and not s.is_road_building
                      and s.player_state[self.k + "HAS_ROLLED"])
                     or (not mine and s.current_prompt == ActionPrompt.PLAY_TURN
                         and s.colors[s.current_turn_index] != me))
        if ends_turn and mine and self.stop_mode == "end":
            s = C.after(s, Action(me, ActionType.END_TURN, None))
        v = self.val(s)
        if ends_turn and self.p["seven_risk"]:
            v = self.seven_risk(s, v)
        return v

    def horizon(self, s):
        """Score a position where the search runs out of depth with the turn still going. In
        "proper" mode it is the mid-turn position itself (the model knows we may still act)."""
        if self.stop_mode == "proper":
            return self.val(s)
        return self.leaf(s)

    def one_ply(self, state, actions):
        best_i, best_v = 0, -float("inf")
        for i, a in enumerate(actions):
            v = sum(p * self.val(s) for p, s in self.outs(state, a))
            if v > best_v:
                best_i, best_v = i, v
        return best_i

    def pre_roll(self, state, actions):
        """Roll first unless the robber sits on our own production: a knight now frees this roll.
        Every other development card is at least as good after the roll."""
        knight = next((i for i, a in enumerate(actions)
                       if a.action_type == ActionType.PLAY_KNIGHT_CARD), None)
        roll = next(i for i, a in enumerate(actions) if a.action_type == ActionType.ROLL)
        if knight is None:
            return roll
        board = state.board
        tile = board.map.land_tiles[board.robber_coordinate]
        if tile.resource is None:
            return roll
        for n in tile.nodes.values():
            b = board.buildings.get(n)
            if b is not None and b[0] == self.me:
                return knight
        return roll

    # ------------------------------------------------------------------ discards
    def discard(self, state, actions):
        """Search the multiset of cards to discard (the order does not matter, so a memo collapses
        it to at most a few dozen hands) and play one card of the best set."""
        memo = {}
        k = self.k
        me = self.me
        if state.discard_counts[self.idx] > self.p["discard_max"]:
            # C(n + 4, 4) hands to try: fine up to 4 cards (70), not for a 20-card hoard
            return self.one_ply(state, actions)

        def best(s):
            ps = s.player_state
            key = tuple(ps[k + r + "_IN_HAND"] for r in C.RES)
            if key in memo:
                return memo[key]
            if not (s.current_prompt == ActionPrompt.DISCARD
                    and s.colors[s.current_player_index] == me):
                v = self.val(s)
            else:
                v = -float("inf")
                for r in C.RES:
                    if ps[k + r + "_IN_HAND"] > 0:
                        v = max(v, best(C.after(s, Action(me, ActionType.DISCARD_RESOURCE, r))))
            memo[key] = v
            return v

        best_i, best_v = 0, -float("inf")
        for i, a in enumerate(actions):
            v = best(C.after(state, a))
            if v > best_v:
                best_i, best_v = i, v
        return best_i

    # ------------------------------------------------------------------ own-turn search
    def deepen(self, state, actions):
        values = None
        depth_done = 0
        self.memo = {}          # keyed by (position, depth left): valid across iterations
        root_k = self.p["root_k"]
        for depth in range(1, self.p["depth"] + 1):
            self.timed = depth > 1           # depth 1 always completes
            try:
                if depth == 1 or not root_k or len(actions) <= root_k:
                    vals = [self.root_value(state, a, depth) for a in actions]
                else:
                    # Deeper search only for the best root_k so far. The others keep their
                    # shallower value, a lower bound: search never scores below stopping.
                    order = sorted(range(len(actions)), key=lambda i: -values[i])[:root_k]
                    vals = list(values)
                    for i in order:
                        vals[i] = self.root_value(state, actions[i], depth)
            except Timeout:
                break
            values = vals
            depth_done = depth
            if time.process_time() > self.t_end:
                break
        self.stats["depth_done"][depth_done] += 1
        self.stats["nodes"] += self.nodes
        best = max(range(len(actions)), key=lambda i: values[i])
        return best

    def root_value(self, s, a, depth):
        t = a.action_type
        if t == ActionType.END_TURN:
            return self.leaf(C.after(s, a))
        total = 0.0
        for p, s2 in self.outs(s, a):
            total += p * self.search(s2, depth - 1)
        return total

    def search(self, s, depth):
        """Best value reachable from s by our own actions before the turn ends (stopping counts:
        we may end the turn here). Turn ends are scored with self.leaf, the depth limit with
        self.horizon. A robber or free-road prompt with expand_forced is played out even past
        the depth limit: a knight is worth its best placement, not the empty prompt."""
        self.tick()
        me = self.me
        if s.colors[s.current_player_index] != me:
            return self.leaf(s)
        prompt = s.current_prompt
        must_act = prompt == ActionPrompt.MOVE_ROBBER or s.is_road_building
        if prompt == ActionPrompt.PLAY_TURN and not s.player_state[self.k + "HAS_ROLLED"] \
                and not s.is_road_building:
            return self.leaf(s)          # before a roll: do not plan through the dice
        if prompt not in (ActionPrompt.PLAY_TURN, ActionPrompt.MOVE_ROBBER):
            return self.leaf(s)
        if depth <= 0 and not (must_act and self.expand_forced):
            return self.horizon(s)
        key = self.sig(s, depth)
        hit = self.memo.get(key)
        if hit is not None:
            return hit
        if must_act:
            best = -float("inf")
        elif self.stop_mode == "proper":
            best = self.leaf(C.after(s, Action(me, ActionType.END_TURN, None)))
        else:
            best = self.leaf(s)
        for a in self.children(s, must_act):
            v = 0.0
            for p, s2 in self.outs(s, a):
                v += p * self.search(s2, depth - 1)
            if v > best:
                best = v
        if best == -float("inf"):
            best = self.horizon(s)
        self.memo[key] = best
        return best

    def sig(self, s, depth):
        ps = s.player_state
        k = self.k
        o = f"P{1 - self.idx}_"
        bbc = s.buildings_by_color[self.me]
        return (depth, s.current_prompt, s.is_road_building, s.free_roads_available,
                s.board.robber_coordinate,
                tuple(ps[k + r + "_IN_HAND"] for r in C.RES),
                tuple(ps[o + r + "_IN_HAND"] for r in C.RES),
                tuple(ps[k + d + "_IN_HAND"] for d in C.DEVS),
                ps[k + "HAS_PLAYED_DEVELOPMENT_CARD_IN_TURN"],
                tuple(sorted(bbc.get(ROAD, ()))), tuple(sorted(bbc.get(SETTLEMENT, ()))),
                tuple(sorted(bbc.get(CITY, ()))))

    def children(self, s, must_act):
        """Actions worth expanding at an interior node."""
        me = self.me
        acts = generate_playable_actions(s)
        ps = s.player_state
        k = self.k
        hand = [ps[k + r + "_IN_HAND"] for r in C.RES]
        out, roads, robbers, trades = [], [], [], []
        targets = None
        inner_roads = self.p["inner_roads"] or s.is_road_building
        for a in acts:
            t = a.action_type
            if t == ActionType.END_TURN:
                continue
            if t == ActionType.BUILD_ROAD:
                if inner_roads:
                    roads.append(a)
            elif t == ActionType.MOVE_ROBBER:
                robbers.append(a)
            elif t == ActionType.MARITIME_TRADE:
                if self.p["trade_filter"]:
                    if targets is None:
                        targets = self.targets(s)
                    if not self.trade_relevant(a, hand, targets):
                        continue
                trades.append(a)
            else:
                out.append(a)
        out.extend(trades)
        rk = self.p["road_k"]
        if len(roads) > rk:
            scored = sorted(((self.val(C.after(s, a)), i) for i, a in enumerate(roads)),
                            reverse=True)
            roads = [roads[i] for _, i in scored[:rk]]
        out.extend(roads)
        bk = self.p["robber_k"]
        if len(robbers) > bk:
            scored = sorted(((sum(p * self.val(x) for p, x in C.outcomes(s, a, me)), i)
                             for i, a in enumerate(robbers)), reverse=True)
            robbers = [robbers[i] for _, i in scored[:bk]]
        out.extend(robbers)
        return out

    def targets(self, s):
        """Cost vectors of the builds that have somewhere to go right now."""
        ps = s.player_state
        k = self.k
        me = self.me
        bbc = s.buildings_by_color[me]
        t = []
        if ps[k + "CITIES_AVAILABLE"] > 0 and bbc.get(SETTLEMENT):
            t.append(COSTS[0])
        if ps[k + "SETTLEMENTS_AVAILABLE"] > 0 and s.board.buildable_node_ids(me):
            t.append(COSTS[1])
        if self.p["trade_for_roads"] and ps[k + "ROADS_AVAILABLE"] > 0 \
                and s.board.buildable_edges(me):
            t.append(COSTS[2])
        if s.development_listdeck:
            t.append(COSTS[3])
        return t

    @staticmethod
    def trade_relevant(a, hand, targets):
        v = a.value
        give = C.RI[v[0]]
        n = sum(1 for x in v[:4] if x is not None)
        get = C.RI[v[4]]
        for cost in targets:
            if cost[get] > hand[get] and hand[give] - n >= cost[give]:
                return True
        return False

    # ------------------------------------------------------------------ opponent's roll (b)
    def seven_risk(self, s, v):
        """Expectimax over the dice between this turn's end and our next chance to build, kept to
        the one outcome our choice changes: with more than 7 cards, a 7 (on the opponent's roll or
        on ours, P = 1 - (5/6)^2) halves the hand. Returns v minus P times the value our best
        discard loses. The robber's placement is left out: it hits us whatever we do now."""
        ps = s.player_state
        k = self.k
        hand = [ps[k + r + "_IN_HAND"] for r in C.RES]
        n = sum(hand)
        if n <= 7:
            return v
        s = C.copy_state(s)
        ps = s.player_state
        keys = [k + r + "_IN_HAND" for r in C.RES]
        for _ in range(n // 2):
            best_r, best_v = None, -float("inf")
            for key in keys:
                if ps[key] > 0:
                    ps[key] -= 1
                    x = self.val(s)
                    ps[key] += 1
                    if x > best_v:
                        best_r, best_v = key, x
            ps[best_r] -= 1
        lost = v - self.val(s)
        return v - self.p["p_seven"] * max(lost, 0.0)
