"""mbot: v2 (learned value, 1-ply search, obot's opening) plus a lookahead through the opponent's
whole next turn, with the opponent played exactly as F plays.

F is deterministic given its own random draws: it plays the argmax of its value function over its
successors, and mb_core.f_value reproduces that value exactly. So where the 1-ply search is unsure
(the best candidates are within `look_gap` of each other), each of the top `look_k` candidates is
followed to the start of our next turn:
  1. the candidate is applied (one sampled outcome for random results), and the rest of our turn is
     played greedily by the 1-ply search, up to `finish_cap` actions, then END_TURN;
  2. the opponent's roll is enumerated over the dice sums, merging sums whose payouts are identical;
     on a 7 both sides discard (we by our value, F by its value) and F moves the robber;
  3. F plays its turn: argmax of f_value over its successors, as F does, up to `opp_cap` actions;
  4. the position at the start of our next turn is scored by the learned value from our seat.
The candidate with the best expectation is played. Everything else is v2.
"""
import json
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mb_core as C  # noqa: E402
from catanatron.apply_action import apply_action, yield_resources  # noqa: E402
from catanatron.models.actions import generate_playable_actions, robber_possibilities  # noqa: E402
from catanatron.models.enums import Action, ActionPrompt, ActionRecord, ActionType  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

DEFAULTS = {
    "weights": "mb_value.json",
    "w": {"disc_me": -0.15},
    "opening": {"open_mode": "lookahead", "open_score": "lin"},
    "low_cpu_s": 0.060,
    # opponent-turn lookahead
    "look": True,
    "look_k": 3,              # candidates followed through the opponent's turn
    "look_gap": 0.02,         # ... only those within this much (P(win)) of the 1-ply best
    "look_min_cpu": 0.350,    # skip the lookahead when less clock than this is left
    "look_max_s": 0.150,      # CPU a decision may spend on candidates
    "look_reserve_s": 0.250,  # clock never spent by the lookahead (left for the rest of the game)
    "finish_cap": 4,          # our own actions simulated after the candidate, before END_TURN
    "opp_cap": 8,             # opponent decisions simulated in its turn
}


class LinearValue:
    """P(win) = sigmoid(w . (x - mu) / sd + b), loaded from JSON written by mnm.tools.train."""

    def __init__(self, path, overrides=None):
        with open(path) as fh:
            d = json.load(fh)
        nb = len(d["features"])
        assert C.FEATURES[:nb] == d["features"], "weights fit other features"
        w = [c / s for c, s in zip(d["coef"], d["sd"])]
        self.b = d["intercept"] - sum(c * m for c, m in zip(w, d["mu"]))
        self.w = w
        for name, v in (overrides or {}).items():
            i = d["features"].index(name)
            self.b += (self.w[i] - v) * d["mu"][i]
            self.w[i] = v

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
        self.opening = None
        if self.p.get("opening"):
            from mb_open import Opening
            self.opening = Opening(self.p["opening"])
        self.value = LinearValue(os.path.join(HERE, self.p["weights"]), self.p.get("w"))
        self.stats = {"look": 0, "changed": 0}

    # ------------------------------------------------------------------ entry point
    def decide(self, obs, playable_actions):
        try:
            return self._decide(obs, playable_actions)
        except Exception:
            pass
        try:
            state, me = obs._game.state, obs.me
            vals = [C.f_value(C.after(state, a), me) for a in playable_actions]
            return max(range(len(vals)), key=vals.__getitem__)
        except Exception:
            return 0

    def _decide(self, obs, playable_actions):
        t0 = time.process_time()
        state = obs._game.state
        me = obs.me
        self.vps_to_win = obs._game.vps_to_win
        self.deadline_tight = obs.cpu_left is not None and obs.cpu_left < self.p["low_cpu_s"]
        actions = playable_actions
        types = {a.action_type for a in actions}

        if self.opening is not None and state.is_initial_build_phase:
            i = self.opening.choose(state, me, actions, obs.cpu_left)
            if i is not None:
                return i
        if ActionType.ROLL in types:
            return self.pre_roll(state, me, actions)

        vals = [self.action_value(state, me, a) for a in actions]
        order = sorted(range(len(actions)), key=lambda i: -vals[i])
        best = order[0]
        p = self.p
        if (p["look"] and len(order) > 1 and state.current_prompt == ActionPrompt.PLAY_TURN
                and not state.is_road_building
                and vals[order[0]] - vals[order[1]] < p["look_gap"]
                and obs.cpu_left is not None and obs.cpu_left > p["look_min_cpu"]):
            cands = [i for i in order[:p["look_k"]] if vals[best] - vals[i] < p["look_gap"]]
            scores = {}
            crn = len(state.action_records)
            budget = min(p["look_max_s"], obs.cpu_left - p["look_reserve_s"])
            last = 0.0
            for i in cands:
                used = time.process_time() - t0
                if used + 1.5 * last > budget:   # the next candidate would likely overrun
                    break
                if p.get("crn", True):         # common random numbers: paired simulations
                    random.seed(crn)
                    self.rng.seed(crn)
                t1 = time.process_time()
                scores[i] = self.lookahead(state, me, actions[i])
                last = time.process_time() - t1
            if len(scores) > 1:
                self.stats["look"] += 1
                pick = max(scores, key=scores.__getitem__)
                self.stats["changed"] += pick != best
                best = pick
        return best

    # ------------------------------------------------------------------ 1-ply evaluation (v2)
    def won(self, s, color):
        return s.player_state[f"P{s.color_to_index[color]}_ACTUAL_VICTORY_POINTS"] >= self.vps_to_win

    def v(self, s, me):
        if self.won(s, me):
            return 1.0
        return self.value(s, me)

    def expected(self, state, me, action):
        return sum(p * self.v(s, me) for p, s in C.outcomes(state, action, me))

    def action_value(self, state, me, a):
        t = a.action_type
        if t == ActionType.PLAY_KNIGHT_CARD and not self.deadline_tight:
            s = C.after(state, a)
            return max(self.expected(s, me, ra) for ra in robber_possibilities(s, me))
        if t == ActionType.PLAY_ROAD_BUILDING and not self.deadline_tight:
            s = self.road_building(C.after(state, a), me, a)
            return self.v(s, me)
        return self.expected(state, me, a)

    def road_building(self, s, me, a):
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

    def pre_roll(self, state, me, actions):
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
    def sample(self, state, a, me):
        """One successor, drawn with the probabilities of mb_core.outcomes."""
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
        if a.action_type == ActionType.BUY_DEVELOPMENT_CARD and self.p.get("dev_swap", True):
            # Follow one card through the opponent's turn and average the leaf over the card types:
            # F's play never depends on our hidden cards, so only the leaf changes with the card.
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
            if d == base:
                s2 = s
            else:
                s2 = C.copy_state(s)
                ps = s2.player_state
                if ps[k + base + "_IN_HAND"] > 0:
                    ps[k + base + "_IN_HAND"] -= 1
                    ps[k + d + "_IN_HAND"] += 1
                    if d == "VICTORY_POINT":
                        ps[k + "ACTUAL_VICTORY_POINTS"] += 1
            if self.won(s2, me):
                total += p              # the card would have won on our turn, before theirs
            elif self.won(s2, opp):
                pass
            else:
                total += p * self.v(s2, me)
        return total

    def finish_turn(self, s, me):
        """Play the rest of our turn greedily (1-ply), then END_TURN."""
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
            acts = generate_playable_actions(s)
            end = next((a for a in acts if a.action_type == ActionType.END_TURN), None)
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
        if s.colors[s.current_player_index] == me:
            return self.leaf(s, me, opp, swap)   # the lookahead did not reach the opponent's turn
        if s.current_prompt != ActionPrompt.PLAY_TURN or s.player_state[
                f"P{s.color_to_index[opp]}_HAS_ROLLED"]:
            return self.leaf(s, me, opp, swap)
        roll = Action(opp, ActionType.ROLL, None)
        total = 0.0
        for prob, dice in self.dice_buckets(s):
            s1 = C.copy_state(s)
            apply_action(s1, roll, ActionRecord(roll, dice))
            s1 = self.play_f(s1, me, opp)
            total += prob * self.leaf(s1, me, opp, swap)
        return total

    def play_f(self, s, me, opp):
        """The opponent's turn as F plays it; our own discards on its 7 by our value."""
        for _ in range(self.p["opp_cap"]):
            color = s.colors[s.current_player_index]
            if color == me and s.current_prompt not in (ActionPrompt.DISCARD,):
                return s                 # back to us: our turn starts
            acts = generate_playable_actions(s)
            if len(acts) == 1:
                s = C.after(s, acts[0])
            elif color == me:
                best_s, best_v = None, -float("inf")
                for a in acts:
                    s2 = C.after(s, a)
                    v = self.v(s2, me)
                    if v > best_v:
                        best_s, best_v = s2, v
                s = best_s
            else:
                best_s, best_v = None, -float("inf")
                for a in acts:
                    s2 = C.after(s, a)   # random steal or card, as in F's own copy
                    v = C.f_value(s2, opp)
                    if v > best_v:
                        best_s, best_v = s2, v
                s = best_s
            if self.won(s, opp):
                return s
        return s
