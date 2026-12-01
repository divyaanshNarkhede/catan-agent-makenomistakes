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
    # obot's snake-draft lookahead with a learned configuration score (mnm/bots/obot): opponent
    # modelled as F's greedy pick. v1 0.683 / 0.698 -> 0.738 / 0.738 vs F on seeds 990000 / 500000
    # with the score fitted on F's middle game; refitted on this agent's own middle game (16k games,
    # asymmetric fit) -> 0.810 / 0.790.
    "opening": {"open_mode": "lookahead", "open_score": "lin", "open_road": "f",
                "open_weights": "mnm_open_weights_v2a.json"},
    "low_cpu_s": 0.060,       # below this much clock left, stop expanding knights / road building
}


class LinearValue:
    """P(win) = sigmoid(w . (x - mu) / sd + b), loaded from JSON written by mnm.tools.train."""

    def __init__(self, path, overrides=None, gscale=None):
        with open(path) as fh:
            d = json.load(fh)
        if gscale:                       # multiply each feature group's weights (mean kept)
            d = dict(d)
            d["coef"] = [c * gscale.get(C.GROUP_OF.get(n.split("*")[0]), 1.0)
                         for c, n in zip(d["coef"], d["features"])]
            d["intercept"] += sum((c0 - c1) * m / s for c0, c1, m, s in zip(
                json.load(open(path))["coef"], d["coef"], d["mu"], d["sd"]))
        # A "phase" fit has every feature twice: plain, then times the game phase (C.phase).
        self.phase = bool(d.get("phase"))
        nb = len(d["features"]) // 2 if self.phase else len(d["features"])
        # Weights may cover a prefix of the feature list (older fits): zip() then stops there.
        assert C.FEATURES[:nb] == d["features"][:nb], "weights fit other features"
        w = [c / s for c, s in zip(d["coef"], d["sd"])]
        self.b = d["intercept"] - sum(c * m for c, m in zip(w, d["mu"]))
        self.w, self.wp = w[:nb], w[nb:]
        # Hand-set weights, in raw feature units (logit per unit). The intercept moves so that the
        # mean position keeps its value.
        for name, v in (overrides or {}).items():
            i = d["features"].index(name)
            self.b += (self.w[i] - v) * d["mu"][i]
            self.w[i] = v

    def __call__(self, state, me):
        z = self.b
        f = C.features(state, me)
        for w, x in zip(self.w, f):
            z += w * x
        if self.phase:
            zp = 0.0
            for w, x in zip(self.wp, f):
                zp += w * x
            z += C.phase(f) * zp
        if z > 30:
            return 1.0
        if z < -30:
            return 0.0
        return 1.0 / (1.0 + math.exp(-z))


class MLPValue:
    """P(win) from a small ReLU network fitted by mnm.tools.train_mlp, evaluated with numpy.
    `extra` adds hand-set terms to the output logit, in raw feature units."""

    def __init__(self, path, extra=None):
        import numpy as np
        self.np = np
        d = np.load(path)
        names = [str(x) for x in d["names"]]
        assert names == C.FEATURES, "network fitted on other features"
        self.mu, self.sd = d["mu"].astype(np.float64), d["sd"].astype(np.float64)
        n = int(d["nlayers"])
        self.Ws = [d[f"W{i}"].astype(np.float64) for i in range(n)]
        self.bs = [d[f"b{i}"].astype(np.float64) for i in range(n)]
        self.extra = [(C.FEATURES.index(k), w) for k, w in (extra or {}).items()]

    def __call__(self, state, me):
        np = self.np
        f = C.features(state, me)
        h = (np.asarray(f) - self.mu) / self.sd
        for W, b in zip(self.Ws[:-1], self.bs[:-1]):
            h = h @ W + b
            np.maximum(h, 0.0, out=h)
        z = float(h @ self.Ws[-1][:, 0] + self.bs[-1][0])
        for i, w in self.extra:
            z += w * f[i]
        if z > 30:
            return 1.0
        if z < -30:
            return 0.0
        return 1.0 / (1.0 + math.exp(-z))


class Agent:
    def __init__(self, params=None):
        self.p = dict(DEFAULTS)
        cfg = os.path.join(HERE, "mnm_config.json")   # a submission's own settings, if packaged
        if os.path.exists(cfg):
            with open(cfg) as fh:
                self.p.update(json.load(fh))
        self.p.update(params or {})
        self.rng = random.Random(0)
        self.base = self._profile(self.p)
        # Optional second profile, used once the opponent has been identified as F (mnm_oppid):
        # params in "vs_f" override the base ones against F only.
        self.vs_f = self.oppid = None
        if self.p.get("vs_f"):
            from mnm_oppid import OpponentID
            pf = dict(self.p)
            pf.update(self.p["vs_f"])
            self.vs_f = self._profile(pf)
            self.oppid = OpponentID()
        self.opening, self.value = self.base

    def _profile(self, p):
        """(opening, value function) for one set of params."""
        opening = None
        if p.get("opening"):
            from mnm_open import Opening    # obot's snake-draft lookahead (mnm/bots/obot)
            opening = Opening(p["opening"])
        if p["mode"] == "lv":
            value = LinearValue(os.path.join(HERE, p["weights"]), p.get("w"), p.get("gscale"))
        elif p["mode"] == "mlp":
            value = MLPValue(os.path.join(HERE, p["mlp"]), p.get("w"))
        else:
            value = lambda s, me: C.f_value(s, me)  # noqa: E731
        return opening, value

    # ------------------------------------------------------------------ entry point
    def decide(self, obs, playable_actions):
        try:
            return self._decide(obs, playable_actions)
        except Exception:
            pass
        try:                              # fallback: F's greedy choice, no lookahead
            state, me = obs._game.state, obs.me
            vals = [C.f_value(C.after(state, a), me) for a in playable_actions]
            return max(range(len(vals)), key=vals.__getitem__)
        except Exception:
            return 0

    def _decide(self, obs, playable_actions):
        state = obs._game.state          # the harness's masked copy: hidden cards already redrawn
        me = obs.me
        self.vps_to_win = obs._game.vps_to_win
        self.deadline_tight = obs.cpu_left is not None and obs.cpu_left < self.p["low_cpu_s"]
        if self.oppid is not None:
            self.oppid.observe(state, me)
            self.opening, self.value = self.vs_f if self.oppid.is_f() else self.base
        actions = playable_actions
        types = {a.action_type for a in actions}

        if self.opening is not None and state.is_initial_build_phase:
            i = self.opening.choose(state, me, actions, obs.cpu_left)
            if i is not None:
                return i

        if ActionType.ROLL in types:
            return self.pre_roll(state, me, actions)

        best_i, best_v = 0, -float("inf")
        for i, a in enumerate(actions):
            v = self.action_value(state, me, a)
            if v > best_v:
                best_i, best_v = i, v
        return best_i

    # ------------------------------------------------------------------ evaluation
    def v(self, s, me):
        """V(s), except that a position where we have already won is worth exactly 1."""
        k = f"P{s.color_to_index[me]}_ACTUAL_VICTORY_POINTS"
        if s.player_state[k] >= self.vps_to_win:
            return 1.0
        return self.value(s, me)

    def expected(self, state, me, action):
        return sum(p * self.v(s, me) for p, s in C.outcomes(state, action, me))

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
                    v = self.v(s2, me)
                    if v > best_v:
                        best_s, best_v = s2, v
                s = best_s
            return self.v(s, me)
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
