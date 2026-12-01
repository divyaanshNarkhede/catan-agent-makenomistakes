"""hbot: F's value function, fixed where the F-vs-F logs show F is weak, in a fast 1-ply search.

The search is the main agent's: score the position after each legal action and play the best, with
random results enumerated (a steal weighted by the victim's hand, a development card by the unseen
pile), a knight scored with its best robber placement, Road Building with its two free roads.

The value is F's (catanatron base_fn, DEFAULT_WEIGHTS, re-implemented exactly in hb_core.f_value)
plus terms that are all OFF by default, so the defaults reproduce F's judgement and every fix can be
measured alone through Agent(params=...):

  spend_above   rule: never end the turn holding more than this many cards if a dev card or a road
                can be bought instead (F discards ~8.6 cards a game). None = off.
  disc_w        value of one card for the expected discard, p7 * floor(n/2), when holding > 7
  dev_w         extra value per unplayed non-VP development card (F: 10 per card of any kind)
  knight_w      extra value per knight played (F: 10.1)
  vpcard_w      value per hidden victory-point card held (F counts public points only)
  win_w         bonus when our actual points reach the target: take a win when it is there
  port_w        production units added per unit produced of a resource we hold a 2:1 port for
  port3_w       production units added per unit of total production when we hold a 3:1 port
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hb_core as C  # noqa: E402
from catanatron.models.actions import generate_playable_actions, robber_possibilities  # noqa: E402
from catanatron.models.enums import ActionType  # noqa: E402

DEFAULTS = {
    "spend_above": None,
    "spend_trades": False,   # with spend_above: may also trade (only at 3:1 or 2:1) to get there
    "disc_w": 0.0,
    "p7": 0.306,
    "dev_w": 0.0,
    "knight_w": 0.0,
    "vpcard_w": 0.0,
    "win_w": 0.0,
    "port_w": 0.0,
    "port3_w": 0.0,
    "city_w": 0.0,           # value of progress toward a city, (min(wheat,2)+min(ore,3))/5
    "lr_w": 0.0,             # longest-road race: per segment of (our length - theirs), clamped +-2
    "lr_min": 4,             # ... counted once either road is at least this long
    "lr_clamp": 2,
    "vp_late_at": None,      # from this many actual points on, a VP card is worth vpcard_late_w
    "vpcard_late_w": 3e14,
    "opp_reach_w": 0.0,      # blocking: minus this times the opponent's 1-road reachable production
    "opp_nbuild_w": 0.0,     # blocking: minus this per buildable node in the opponent's network
    "look2": False,          # score a trade / Year of Plenty / Monopoly by the best build it enables:
                             # True: any build or dev card; "vp": settlement or city only;
                             # "vp3": as "vp", and a trade may be followed by one more trade
    "look_road": False,      # with look2: also score a road by the settlement it opens this turn
    "trade_pen": 0.0,        # with look2: penalty on a trade that completes no settlement or city
    "low_cpu_s": 0.060,
}

LOOK2_FROM = (ActionType.MARITIME_TRADE, ActionType.PLAY_YEAR_OF_PLENTY, ActionType.PLAY_MONOPOLY)
VP_BUILDS = (ActionType.BUILD_SETTLEMENT, ActionType.BUILD_CITY)

SPEND_TYPES = (ActionType.BUY_DEVELOPMENT_CARD, ActionType.BUILD_ROAD,
               ActionType.BUILD_SETTLEMENT, ActionType.BUILD_CITY)


def extra_terms(state, me, p, info):
    """Everything hbot adds to F's value, in F's units. Can be added to any F-scaled value."""
    i = state.color_to_index[me]
    k = f"P{i}_"
    ps = state.player_state
    v = 0.0
    if p["win_w"] and ps[k + "ACTUAL_VICTORY_POINTS"] >= 10:
        v += p["win_w"]
    if p["vpcard_w"]:
        late = p["vp_late_at"] is not None and ps[k + "ACTUAL_VICTORY_POINTS"] >= p["vp_late_at"]
        v += (p["vpcard_late_w"] if late else p["vpcard_w"]) * ps[k + "VICTORY_POINT_IN_HAND"]
    if p["dev_w"]:
        v += p["dev_w"] * (ps[k + "KNIGHT_IN_HAND"] + ps[k + "ROAD_BUILDING_IN_HAND"]
                           + ps[k + "YEAR_OF_PLENTY_IN_HAND"] + ps[k + "MONOPOLY_IN_HAND"])
    if p["knight_w"]:
        v += p["knight_w"] * ps[k + "PLAYED_KNIGHT"]
    if p["disc_w"]:
        n = sum(ps[k + r + "_IN_HAND"] for r in C.RES)
        # Only once the roll is behind us (or it is the opponent's turn): before our own roll the
        # hand can still be spent after the roll.
        mine_now = state.colors[state.current_player_index] == me
        if n > 7 and (not mine_now or ps[k + "HAS_ROLLED"]):
            v -= p["disc_w"] * p["p7"] * (n // 2)
    if p["opp_reach_w"] or p["opp_nbuild_w"]:
        _, r1o, nbo = C.reach(state, state.colors[1 - i], info)
        v -= p["opp_reach_w"] * r1o + p["opp_nbuild_w"] * nbo
    if p["lr_w"]:
        o = f"P{1 - i}_"
        a, b = ps[k + "LONGEST_ROAD_LENGTH"], ps[o + "LONGEST_ROAD_LENGTH"]
        if max(a, b) >= p["lr_min"]:
            c = p["lr_clamp"]
            v += p["lr_w"] * max(-c, min(c, a - b))
    if p["city_w"] and ps[k + "CITIES_AVAILABLE"] > 0 and state.buildings_by_color[me].get("SETTLEMENT"):
        v += p["city_w"] * (min(ps[k + "WHEAT_IN_HAND"], 2) + min(ps[k + "ORE_IN_HAND"], 3)) / 5.0
    if p["port_w"] or p["port3_w"]:
        robber_tid = info.coord_tile_id[state.board.robber_coordinate]
        pm = C.eff_production(state, me, info, robber_tid)
        ports = state.board.get_player_port_resources(me)
        if p["port_w"]:
            v += p["port_w"] * 1e8 * sum(pm[C.RI[r]] for r in ports if r is not None)
        if p["port3_w"] and None in ports:
            v += p["port3_w"] * 1e8 * sum(pm)
    return v


class Agent:
    def __init__(self, params=None):
        self.p = dict(DEFAULTS)
        self.p.update(params or {})
        self.has_extra = any(self.p[k] for k in ("disc_w", "dev_w", "knight_w", "vpcard_w",
                                                  "win_w", "port_w", "port3_w", "city_w", "lr_w",
                                                  "opp_reach_w", "opp_nbuild_w"))

    def value(self, state, me):
        info = C.map_info(state)
        v = C.f_value(state, me, info)
        if self.has_extra:
            v += extra_terms(state, me, self.p, info)
        return v

    # ------------------------------------------------------------------ entry point
    def decide(self, obs, playable_actions):
        state = obs._game.state          # the harness's masked copy: hidden cards already redrawn
        me = obs.me
        self.tight = obs.cpu_left is not None and obs.cpu_left < self.p["low_cpu_s"]
        actions = playable_actions
        types = {a.action_type for a in actions}
        if ActionType.ROLL in types:
            return self.pre_roll(state, me, actions)

        values = [self.action_value(state, me, a) for a in actions]
        best_i = max(range(len(actions)), key=values.__getitem__)

        sa = self.p["spend_above"]
        if (sa is not None and actions[best_i].action_type == ActionType.END_TURN
                and sum(obs.my_resources.values()) > sa):
            cand = [i for i, a in enumerate(actions) if a.action_type in SPEND_TYPES]
            if not cand and self.p["spend_trades"]:
                cand = [i for i, a in enumerate(actions)
                        if a.action_type == ActionType.MARITIME_TRADE and a.value[3] is None]
            if cand:
                best_i = max(cand, key=values.__getitem__)
        return best_i

    # ------------------------------------------------------------------ evaluation
    def expected(self, state, me, action):
        return sum(p * self.value(s, me) for p, s in C.outcomes(state, action, me))

    def look_vp(self, s, me, depth):
        """Value of s after a trade: the best of stopping here, a settlement or city now, or (depth
        permitting) one more trade followed by the same."""
        best = self.value(s, me)
        for b in generate_playable_actions(s):
            bt = b.action_type
            if bt in VP_BUILDS:
                best = max(best, self.value(C.after(s, b), me))
            elif bt == ActionType.MARITIME_TRADE and depth > 1:
                best = max(best, self.look_vp(C.after(s, b), me, depth - 1))
        return best

    def action_value(self, state, me, a):
        t = a.action_type
        look = self.p["look2"]
        if look and not self.tight and (t in LOOK2_FROM or (self.p["look_road"]
                                                            and t == ActionType.BUILD_ROAD)):
            s = C.after(state, a)
            if look == "vp3" and t == ActionType.MARITIME_TRADE:
                return self.look_vp(s, me, depth=2)
            stay = self.value(s, me)
            best = stay
            follow = VP_BUILDS if look in ("vp", "vp3") else SPEND_TYPES
            for b in generate_playable_actions(s):
                if b.action_type in follow:
                    best = max(best, self.expected(s, me, b))
            if best == stay and t == ActionType.MARITIME_TRADE:
                best -= self.p["trade_pen"]      # a trade that completes no build this turn
            return best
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

    # ------------------------------------------------------------------ before the roll
    def pre_roll(self, state, me, actions):
        """Roll first, unless the robber sits on our own production and a knight can free it."""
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
