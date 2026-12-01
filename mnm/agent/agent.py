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
from catanatron.apply_action import apply_action, yield_resources  # noqa: E402
from catanatron.models.actions import generate_playable_actions  # noqa: E402
from catanatron.models.enums import (CITY, SETTLEMENT, Action, ActionPrompt,  # noqa: E402
                                     ActionRecord, ActionType)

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
    # mbot's lookahead through the opponent's turn, the opponent played as F (mnm/bots/mbot):
    # +4 points vs F, neutral head-to-head, about 400 ms CPU a game. Off unless a profile turns it
    # on: "vs_f": {"look": true} uses it only once mnm_oppid has identified F.
    "look": False,
    "look_k": 3,              # candidates followed through the opponent's turn
    "look_gap": 0.02,         # ... only those within this much P(win) of the 1-ply best
    "look_min_cpu": 0.350,    # skip the lookahead with less clock than this left
    "look_max_s": 0.150,      # CPU one decision may spend on candidates
    "look_reserve_s": 0.250,  # clock the lookahead never touches
    "finish_cap": 4,          # our own remaining actions simulated before END_TURN
    "opp_cap": 8,             # opponent actions simulated in its turn
    # Win search (v8): the 1-ply search takes every one-action win (a won successor scores 1), but
    # not a win that needs a trade, a free road or Year of Plenty first. When at most win_need
    # points short, search sequences of certain actions for a win this turn.
    "win_search": False,
    "win_need": 3,
    "win_depth": 4,           # actions in the winning sequence
    "win_max_s": 0.025,       # CPU one search may spend
    "win_min_cpu": 0.250,     # skip with less clock than this left
}

# Actions with a random or turn-ending result, never part of a certain win: a development card buy
# (unknown card), a robber move (random steal), the roll, a discard, END_TURN.
WIN_SKIP = (ActionType.BUY_DEVELOPMENT_CARD, ActionType.MOVE_ROBBER, ActionType.ROLL,
            ActionType.DISCARD_RESOURCE, ActionType.END_TURN)
# Actions that can add points themselves, the only ones worth trying as the last of a sequence.
WIN_LAST = (ActionType.BUILD_SETTLEMENT, ActionType.BUILD_CITY, ActionType.BUILD_ROAD,
            ActionType.PLAY_KNIGHT_CARD)
WIN_ORDER = {ActionType.BUILD_CITY: 0, ActionType.BUILD_SETTLEMENT: 1, ActionType.PLAY_KNIGHT_CARD: 2,
             ActionType.PLAY_YEAR_OF_PLENTY: 3, ActionType.PLAY_MONOPOLY: 3,
             ActionType.PLAY_ROAD_BUILDING: 3, ActionType.MARITIME_TRADE: 4, ActionType.BUILD_ROAD: 5}


class LinearValue:
    """P(win) = sigmoid(w . (x - mu) / sd + b), loaded from JSON written by mnm.tools.train.

    `path` may also be a list of [path, alpha]: the logits of several fits are mixed,
    z = sum alpha_i z_i, which is again one linear model (a fit over fewer features counts as
    zero weight on the rest)."""

    def __init__(self, path, overrides=None, gscale=None):
        if not isinstance(path, str):
            self._mix(path, overrides)
            return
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

    def _mix(self, parts, overrides):
        self.phase, self.wp = False, []
        self.w, self.b, mu = [], 0.0, {}
        for path, alpha in parts:
            with open(path) as fh:
                d = json.load(fh)
            nb = len(d["features"])
            assert not d.get("phase") and C.FEATURES[:nb] == d["features"], path
            w = [c / s for c, s in zip(d["coef"], d["sd"])]
            self.w += [0.0] * (nb - len(self.w))
            for j, c in enumerate(w):
                self.w[j] += alpha * c
            self.b += alpha * (d["intercept"] - sum(c * m for c, m in zip(w, d["mu"])))
            for j, m in enumerate(d["mu"]):
                mu.setdefault(j, m)
        for name, v in (overrides or {}).items():
            i = C.FEATURES.index(name)
            self.b += (self.w[i] - v) * mu[i]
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
            self.oppid = OpponentID(min_checks=self.p.get("oppid_min_checks", 6))
        self.opening, self.value, self.look = self.base

    def _profile(self, p):
        """(opening, value function, lookahead on) for one set of params."""
        opening = None
        if p.get("opening"):
            from mnm_open import Opening    # obot's snake-draft lookahead (mnm/bots/obot)
            opening = Opening(p["opening"])
        if p["mode"] == "lv" and p.get("mix"):
            value = LinearValue([(os.path.join(HERE, f), a) for f, a in p["mix"]], p.get("w"))
        elif p["mode"] == "lv":
            value = LinearValue(os.path.join(HERE, p["weights"]), p.get("w"), p.get("gscale"))
        elif p["mode"] == "mlp":
            value = MLPValue(os.path.join(HERE, p["mlp"]), p.get("w"))
        else:
            value = lambda s, me: C.f_value(s, me)  # noqa: E731
        return opening, value, bool(p.get("look"))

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
            self.opening, self.value, self.look = self.vs_f if self.oppid.is_f() else self.base
        actions = playable_actions
        types = {a.action_type for a in actions}

        if self.opening is not None and state.is_initial_build_phase:
            i = self.opening.choose(state, me, actions, obs.cpu_left)
            if i is not None:
                return i

        if ActionType.ROLL in types:
            return self.pre_roll(state, me, actions)

        if (self.p["win_search"] and state.current_prompt == ActionPrompt.PLAY_TURN
                and obs.cpu_left is not None and obs.cpu_left > self.p["win_min_cpu"]):
            k = f"P{state.color_to_index[me]}_ACTUAL_VICTORY_POINTS"
            if self.vps_to_win - state.player_state[k] <= self.p["win_need"]:
                i = self.win_now(state, me, actions)
                if i is not None:
                    return i

        t0 = time.process_time()
        vals = [self.action_value(state, me, a) for a in actions]
        order = sorted(range(len(actions)), key=lambda i: -vals[i])
        best = order[0]
        p = self.p
        if (self.look and len(order) > 1 and state.current_prompt == ActionPrompt.PLAY_TURN
                and not state.is_road_building
                and vals[order[0]] - vals[order[1]] < p["look_gap"]
                and obs.cpu_left is not None and obs.cpu_left > p["look_min_cpu"]):
            # Close call: follow the top candidates to the start of our next turn.
            cands = [i for i in order[:p["look_k"]] if vals[best] - vals[i] < p["look_gap"]]
            scores = {}
            crn = len(state.action_records)
            budget = min(p["look_max_s"], obs.cpu_left - p["look_reserve_s"])
            last = 0.0
            for i in cands:
                if time.process_time() - t0 + 1.5 * last > budget:   # would likely overrun
                    break
                random.seed(crn)                  # common random numbers across candidates
                self.rng.seed(crn)
                t1 = time.process_time()
                scores[i] = self.lookahead(state, me, actions[i])
                last = time.process_time() - t1
            if len(scores) > 1:
                best = max(scores, key=scores.__getitem__)
        return best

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
            return self.v(self.road_building(C.after(state, a), me, a), me)
        return self.expected(state, me, a)

    def road_building(self, s, me, a):
        """The two free roads of Road Building, each the greedy best by V."""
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
        return s

    def best_robber(self, s, me):
        from catanatron.models.actions import robber_possibilities
        best = -float("inf")
        for ra in robber_possibilities(s, me):
            best = max(best, self.expected(s, me, ra))
        return best

    # ------------------------------------------------------------------ win this turn
    def win_now(self, state, me, actions):
        """Index of the first action of a sequence of certain actions that wins this turn, or None.
        Iterative deepening over our own actions, under a CPU budget; the next decision finds the
        rest of the sequence again."""
        t_end = time.process_time() + self.p["win_max_s"]
        cand = sorted((i for i, a in enumerate(actions) if a.action_type not in WIN_SKIP),
                      key=lambda i: WIN_ORDER.get(actions[i].action_type, 6))
        for depth in range(2, self.p["win_depth"] + 1):
            seen = {}
            for i in cand:
                s = C.after(state, actions[i])
                if self.won(s, me):
                    return i
                r = self._win_dfs(s, me, depth - 1, seen, t_end)
                if r is None:
                    return None
                if r:
                    return i
        return None

    def _win_dfs(self, s, me, depth, seen, t_end):
        """True if `depth` more certain actions can win, False if not, None once out of time."""
        if s.colors[s.current_player_index] != me or s.current_prompt != ActionPrompt.PLAY_TURN:
            return False
        if time.process_time() > t_end:
            return None
        key = self._win_key(s, me)
        if seen.get(key, 0) >= depth:     # already searched at least this deep: no win
            return False
        seen[key] = depth
        acts = [a for a in generate_playable_actions(s)
                if a.action_type in (WIN_LAST if depth == 1 else WIN_ORDER)]
        acts.sort(key=lambda a: WIN_ORDER[a.action_type])
        for a in acts:
            s2 = C.after(s, a)
            if self.won(s2, me):
                return True
            if depth > 1:
                r = self._win_dfs(s2, me, depth - 1, seen, t_end)
                if r is None or r:
                    return r
        return False

    def _win_key(self, s, me):
        ps = s.player_state
        k = f"P{s.color_to_index[me]}_"
        return (tuple(ps[k + r + "_IN_HAND"] for r in C.RES),
                tuple(ps[k + d + "_IN_HAND"] for d in C.DEVS),
                ps[k + "HAS_PLAYED_DEVELOPMENT_CARD_IN_TURN"], s.is_road_building,
                s.free_roads_available, ps[k + "ACTUAL_VICTORY_POINTS"],
                tuple(sorted(n for n, b in s.board.buildings.items() if b[0] == me)),
                tuple(sorted(e for e, c in s.board.roads.items() if c == me)))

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

    # ------------------------------------------------------------------ opponent-turn lookahead
    # From mnm/bots/mbot: a candidate is followed through the rest of our turn (greedy), the
    # opponent's roll (dice sums with identical payouts merged) and its turn played as F, and scored
    # at the start of our next turn, so every candidate is compared in the same currency.
    def won(self, s, color):
        return s.player_state[f"P{s.color_to_index[color]}_ACTUAL_VICTORY_POINTS"] >= self.vps_to_win

    def sample(self, state, a, me):
        """One successor, drawn with the probabilities of mnm_core.outcomes."""
        outs = C.outcomes(state, a, me)
        if len(outs) == 1:
            return outs[0][1]
        r = self.rng.random()
        for p, s in outs:
            r -= p
            if r <= 0:
                return s
        return outs[-1][1]

    def lookahead(self, state, me, a):
        swap = None
        if a.action_type == ActionType.BUY_DEVELOPMENT_CARD:
            # Follow one card and average the leaf over the card types: F's play never depends on
            # our hidden cards, so only the leaf changes with the card (one sampled VP card would
            # otherwise decide the comparison).
            pile = C.unseen_dev_counts(state, me)
            total = sum(pile.values())
            base = "KNIGHT" if pile.get("KNIGHT") else next(d for d, c in pile.items() if c)
            s = C.copy_state(state)
            if base not in s.development_listdeck:
                s.development_listdeck.append(base)
            apply_action(s, a, ActionRecord(a, base))
            swap = (base, [(c / total, d) for d, c in pile.items() if c])
        else:
            s = self.sample(state, a, me)
        if self.won(s, me):
            return 1.0
        s = self.finish_turn(s, me)
        if self.won(s, me):
            return 1.0
        return self.opponent_turn(s, me, swap)

    def leaf(self, s, me, opp, swap):
        if swap is None:
            return 0.0 if self.won(s, opp) else self.v(s, me)
        base, mix = swap
        k = f"P{s.color_to_index[me]}_"
        total = 0.0
        for p, d in mix:
            s2 = s
            if d != base:
                s2 = C.copy_state(s)
                ps = s2.player_state
                if ps[k + base + "_IN_HAND"] > 0:
                    ps[k + base + "_IN_HAND"] -= 1
                    ps[k + d + "_IN_HAND"] += 1
                    if d == "VICTORY_POINT":
                        ps[k + "ACTUAL_VICTORY_POINTS"] += 1
            if self.won(s2, me):
                total += p
            elif not self.won(s2, opp):
                total += p * self.v(s2, me)
        return total

    def finish_turn(self, s, me):
        """The rest of our turn, greedy by 1-ply value, then END_TURN."""
        for _ in range(self.p["finish_cap"]):
            if s.colors[s.current_player_index] != me:
                return s
            acts = generate_playable_actions(s)
            if len(acts) == 1:
                s = C.after(s, acts[0])
                continue
            best_a, best_v = None, -float("inf")
            for a in acts:
                v = self.action_value(s, me, a)
                if v > best_v:
                    best_a, best_v = a, v
            if best_a.action_type == ActionType.PLAY_ROAD_BUILDING:
                s = self.road_building(C.after(s, best_a), me, best_a)
            else:
                s = self.sample(s, best_a, me)
            if self.won(s, me):
                return s
        if s.colors[s.current_player_index] == me and s.current_prompt == ActionPrompt.PLAY_TURN:
            end = next((a for a in generate_playable_actions(s)
                        if a.action_type == ActionType.END_TURN), None)
            if end is not None:
                s = C.after(s, end)
        return s

    def dice_buckets(self, s):
        """[(probability, dice)] over the 11 sums, merging sums with identical payouts."""
        buckets = {}
        for total, prob in C.DICE:
            if total == 7:
                key = 7
            else:
                payout, _ = yield_resources(s.board, s.resource_freqdeck, total)
                key = tuple(sorted((c.value, tuple(v)) for c, v in payout.items() if any(v)))
            if key in buckets:
                buckets[key][0] += prob
            else:
                d1 = max(1, total - 6)
                buckets[key] = [prob, (d1, total - d1)]
        return buckets.values()

    def opponent_turn(self, s, me, swap=None):
        opp = s.colors[1 - s.color_to_index[me]]
        if (s.colors[s.current_player_index] == me or s.current_prompt != ActionPrompt.PLAY_TURN
                or s.player_state[f"P{s.color_to_index[opp]}_HAS_ROLLED"]):
            return self.leaf(s, me, opp, swap)
        roll = Action(opp, ActionType.ROLL, None)
        total = 0.0
        for prob, dice in self.dice_buckets(s):
            s1 = C.copy_state(s)
            apply_action(s1, roll, ActionRecord(roll, dice))
            total += prob * self.leaf(self.play_f(s1, me, opp), me, opp, swap)
        return total

    def play_f(self, s, me, opp):
        """The opponent's turn as F plays it; our own discards on its 7 by our value."""
        for _ in range(self.p["opp_cap"]):
            color = s.colors[s.current_player_index]
            if color == me and s.current_prompt != ActionPrompt.DISCARD:
                return s
            acts = generate_playable_actions(s)
            if len(acts) == 1:
                s = C.after(s, acts[0])
            else:
                best_s, best_v = None, -float("inf")
                for a in acts:
                    s2 = C.after(s, a)   # random steal or card, as in F's own copy
                    v = self.v(s2, me) if color == me else C.f_value(s2, opp)
                    if v > best_v:
                        best_s, best_v = s2, v
                s = best_s
            if self.won(s, opp):
                return s
        return s
