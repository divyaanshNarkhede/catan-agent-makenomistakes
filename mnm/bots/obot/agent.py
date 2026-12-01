"""obot: F's value function in a fast 1-ply search, with a better opening (see ob_opening.py).

After the opening this plays as F does (the move whose successor F's value scores highest), in the
fast search of ob_core: random results are enumerated rather than sampled, a knight is scored with
its best robber placement, Road Building with its two free roads, and the roll comes first unless
the robber sits on our production. So any difference from F's results comes from the opening.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ob_core as C  # noqa: E402
from ob_opening import Opening  # noqa: E402
from catanatron.models.actions import robber_possibilities  # noqa: E402
from catanatron.models.enums import ActionType  # noqa: E402

DEFAULTS = {
    # Opening settings default to ob_opening.BEST (snake lookahead, learned score, spot roads).
    # F's own opening is {"open_mode": "greedy_f", "open_road": "f"}.
    "low_cpu_s": 0.060,
}


class Agent:
    def __init__(self, params=None):
        self.p = dict(DEFAULTS)
        self.p.update(params or {})
        self.opening = Opening(self.p)

    def value(self, state, me):
        return C.f_value(state, me)

    def decide(self, obs, playable_actions):
        state = obs._game.state
        me = obs.me
        actions = playable_actions
        if state.is_initial_build_phase:
            i = self.opening.choose(state, me, actions, obs.cpu_left)
            if i is not None:
                return i
        self.tight = obs.cpu_left is not None and obs.cpu_left < self.p["low_cpu_s"]
        types = {a.action_type for a in actions}
        if ActionType.ROLL in types:
            return self.pre_roll(state, me, actions)
        best_i, best_v = 0, -float("inf")
        for i, a in enumerate(actions):
            v = self.action_value(state, me, a)
            if v > best_v:
                best_i, best_v = i, v
        return best_i

    def expected(self, state, me, action):
        return sum(p * self.value(s, me) for p, s in C.outcomes(state, action, me))

    def action_value(self, state, me, a):
        t = a.action_type
        if t == ActionType.PLAY_KNIGHT_CARD and not self.tight:
            s = C.after(state, a)
            return max(self.expected(s, me, ra) for ra in robber_possibilities(s, me))
        if t == ActionType.PLAY_ROAD_BUILDING and not self.tight:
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
