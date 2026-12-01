"""Team makenomistakes: a Catan agent built on a learned value function and a 1-ply search.

The search scores the position after each legal action with V(s), an estimate of P(win | s) fitted
to game outcomes (logistic regression on hand-made features, see mnm_core.features), and plays the
best. Random results are enumerated, not sampled: a steal is weighted by the victim's known hand and
a development card by the unseen pile. Actions whose value only shows one step later are looked at
one step further: a knight with its best robber placement, Road Building with its two free roads.

Acting greedily on the value of a fixed policy improves on that policy (policy improvement), so V
fitted to F-vs-F games already gives an agent that beats F; refitting on our own games iterates.

mode "f" uses F's own value function in the same search, as a baseline.
"""
import json
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mnm_core as C  # noqa: E402
from catanatron.models.enums import CITY, SETTLEMENT, ActionType  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

DEFAULTS = {
    "mode": "lv",             # "lv": learned value; "f": F's value function
    "weights": "mnm_value.json",
    # Hand-set logit weights. The fit gives expected discards almost no weight (F-vs-F outcomes
    # barely depend on them), but the search then ends turns on 8+ cards and loses 13 cards a game
    # to 7s. -0.1 and -0.25 both lifted the win rate vs F from 0.59 to 0.68 (400 games each).
    "w": {"disc_me": -0.15},
    "low_cpu_s": 0.060,       # below this much clock left, stop expanding knights / road building
}


class LinearValue:
    """P(win) = sigmoid(w . (x - mu) / sd + b), loaded from JSON written by mnm.tools.train."""

    def __init__(self, path, overrides=None):
        with open(path) as fh:
            d = json.load(fh)
        # Weights may cover a prefix of the feature list (older fits): zip() then stops there.
        assert C.FEATURES[:len(d["features"])] == d["features"], "weights fit other features"
        self.w = [w / s for w, s in zip(d["coef"], d["sd"])]
        self.b = d["intercept"] - sum(w * m for w, m in zip(self.w, d["mu"]))
        # Hand-set weights, in raw feature units (logit per unit). The intercept moves so that the
        # mean position keeps its value.
        for name, w in (overrides or {}).items():
            i = d["features"].index(name)
            self.b += (self.w[i] - w) * d["mu"][i]
            self.w[i] = w

    def __call__(self, state, me):
        z = self.b
        for w, x in zip(self.w, C.features(state, me)):
            z += w * x
        if z > 30:
            return 1.0
        if z < -30:
            return 0.0
        return 1.0 / (1.0 + math.exp(-z))


class Agent:
    def __init__(self, params=None):
        self.p = dict(DEFAULTS)
        self.p.update(params or {})
        self.rng = random.Random(0)
        if self.p["mode"] == "lv":
            self.value = LinearValue(os.path.join(HERE, self.p["weights"]), self.p.get("w"))
        else:
            self.value = lambda s, me: C.f_value(s, me)

    # ------------------------------------------------------------------ entry point
    def decide(self, obs, playable_actions):
        state = obs._game.state          # the harness's masked copy: hidden cards already redrawn
        me = obs.me
        self.deadline_tight = obs.cpu_left is not None and obs.cpu_left < self.p["low_cpu_s"]
        actions = playable_actions
        types = {a.action_type for a in actions}

        if ActionType.ROLL in types:
            return self.pre_roll(state, me, actions)

        best_i, best_v = 0, -float("inf")
        for i, a in enumerate(actions):
            v = self.action_value(state, me, a)
            if v > best_v:
                best_i, best_v = i, v
        return best_i

    # ------------------------------------------------------------------ evaluation
    def expected(self, state, me, action):
        return sum(p * self.value(s, me) for p, s in C.outcomes(state, action, me))

    def action_value(self, state, me, a):
        t = a.action_type
        if t == ActionType.PLAY_KNIGHT_CARD and not self.deadline_tight:
            s = C.after(state, a)
            return self.best_robber(s, me)
        if t == ActionType.PLAY_ROAD_BUILDING and not self.deadline_tight:
            s = C.after(state, a)
            for _ in range(2):
                if not s.is_road_building:
                    break
                edges = s.board.buildable_edges(me)
                if not edges:
                    break
                best_s, best_v = None, -float("inf")
                for e in edges:
                    s2 = C.after(s, a._replace(action_type=ActionType.BUILD_ROAD, value=e))
                    v = self.value(s2, me)
                    if v > best_v:
                        best_s, best_v = s2, v
                s = best_s
            return self.value(s, me)
        return self.expected(state, me, a)

    def best_robber(self, s, me):
        from catanatron.models.actions import robber_possibilities
        best = -float("inf")
        for ra in robber_possibilities(s, me):
            best = max(best, self.expected(s, me, ra))
        return best

    # ------------------------------------------------------------------ before the roll
    def pre_roll(self, state, me, actions):
        """Rolling first never hurts, except when the robber sits on our own production: then a
        knight now frees this roll. Other development cards are always at least as good after."""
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
            if b is not None and b[0] == me:
                return knight
        return roll
