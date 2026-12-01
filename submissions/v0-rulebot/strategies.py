"""
Popular internet Catan strategies, implemented as bots on ONE shared engine.

Every bot uses the same robber / discard / trade / road-routing / dev-card logic.
Only the strategy "knobs" differ:
  - WEIGHTS      : how much each resource is valued when choosing settlement spots
  - PRIORITY     : build order when several builds are affordable
  - ROAD_MODE    : 'expand' (roads only to reach new spots) or 'longest' (chase Longest Road)
  - KNIGHT_MODE  : 'defensive' (knight only when robbed) or 'aggressive' (play ASAP -> Largest Army)
  - PORT_MULT    : how much 2:1 ports matter
So any win-rate difference comes from strategy, not from implementation quality.
"""
from catanatron.models.player import Player
from catanatron.models.enums import ActionType, ActionPrompt, SETTLEMENT, CITY
from catanatron.models.board import get_node_distances
from catanatron.state_functions import (
    player_num_resource_cards, get_dev_cards_in_hand, get_longest_road_length,
)

RES = ["WOOD", "BRICK", "SHEEP", "WHEAT", "ORE"]
COST = {
    "ROAD": {"WOOD": 1, "BRICK": 1},
    "SETTLEMENT": {"WOOD": 1, "BRICK": 1, "SHEEP": 1, "WHEAT": 1},
    "CITY": {"WHEAT": 2, "ORE": 3},
    "DEV": {"SHEEP": 1, "WHEAT": 1, "ORE": 1},
}
ACTION_OF = {
    "ROAD": ActionType.BUILD_ROAD, "SETTLEMENT": ActionType.BUILD_SETTLEMENT,
    "CITY": ActionType.BUILD_CITY, "DEV": ActionType.BUY_DEVELOPMENT_CARD,
}
def holding_lead(state, color):
    mine = get_longest_road_length(state, color)
    opp = max(get_longest_road_length(state, c) for c in state.colors if c != color)
    return state.board.road_color == color and mine - opp >= 2


PIP = {2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 8: 5, 9: 4, 10: 3, 11: 2, 12: 1}
DIST = None


def proba(n):
    return PIP.get(n, 0) / 36.0


class StrategyBot(Player):
    NAME = "base"
    WEIGHTS = {r: 1.0 for r in RES}
    DIVERSITY = 0.03          # bonus per resource type we don't already produce
    PORT_MULT = 1.0
    PRIORITY = ["CITY", "SETTLEMENT", "DEV", "ROAD"]
    ROAD_MODE = "expand"
    KNIGHT_MODE = "defensive"
    MAX_EXTRA_ROADS = 15

    # ---------- helpers ----------
    def hand(self, state):
        return {r: player_num_resource_cards(state, self.color, r) for r in RES}

    def my_nodes(self, state):
        b = state.buildings_by_color[self.color]
        return b[SETTLEMENT] + b[CITY]

    def my_production(self, state):
        prod = {r: 0.0 for r in RES}
        m = state.board.map
        for n in state.buildings_by_color[self.color][SETTLEMENT]:
            for r, p in m.node_production[n].items():
                prod[r] += p
        for n in state.buildings_by_color[self.color][CITY]:
            for r, p in m.node_production[n].items():
                prod[r] += 2 * p
        return prod

    def node_value(self, state, node):
        m = state.board.map
        mine = self.my_production(state)
        prod = m.node_production[node]
        v = sum(self.WEIGHTS[r] * p for r, p in prod.items())
        v += self.DIVERSITY * sum(1 for r, p in prod.items() if p > 0 and mine[r] == 0)
        for res, nodes in m.port_nodes.items():
            if node in nodes:
                if res is None:
                    v += 0.02 * self.PORT_MULT
                else:  # 2:1 port is worth more the more of that resource we make
                    v += 0.5 * self.PORT_MULT * self.WEIGHTS[res] * (mine[res] + prod.get(res, 0))
        return v

    def deficit(self, state, build):
        h = self.hand(state)
        return {r: max(0, c - h[r]) for r, c in COST[build].items()}

    def road_target_value(self, state, edge):
        """How much closer does this road bring us to a good open settlement spot."""
        global DIST
        if DIST is None:
            DIST = get_node_distances()
        board = state.board
        best = 0.0
        for n in board.board_buildable_ids:
            d = min(DIST[edge[0]][n], DIST[edge[1]][n])
            if d <= 3:
                best = max(best, self.node_value(state, n) * (0.5 ** d))
        return best

    def wants_road(self, game):
        state = game.state
        if self.ROAD_MODE == "longest":
            roads = sum(1 for c in state.board.roads.values() if c == self.color) // 2
            if roads >= 15 or (len(state.buildings_by_color[self.color][SETTLEMENT]) >= 5 and holding_lead(state, self.color)):
                return False
            mine = get_longest_road_length(state, self.color)
            opp = max(get_longest_road_length(state, c) for c in state.colors if c != self.color)
            holding = state.board.road_color == self.color
            if not holding or mine - opp < 2 or len(state.board.buildable_node_ids(self.color)) == 0:
                return True
            return False
        # expand mode: only build roads if we have nowhere to settle yet
        if len(state.buildings_by_color[self.color][SETTLEMENT]) >= 5:
            return False
        return len(state.board.buildable_node_ids(self.color)) == 0

    def pick_road(self, game, actions):
        state = game.state
        if self.ROAD_MODE == "longest":
            base = get_longest_road_length(state, self.color)
            def score(a):
                g = game.copy(); g.execute(a)
                gain = get_longest_road_length(g.state, self.color) - base
                return gain + 2 * self.road_target_value(state, a.value)
        else:
            def score(a):
                return self.road_target_value(state, a.value)
        return max(actions, key=score)

    # ---------- main decision ----------
    def decide(self, game, playable_actions):
        if len(playable_actions) == 1:
            return playable_actions[0]
        state = game.state
        prompt = state.current_prompt
        by_type = {}
        for a in playable_actions:
            by_type.setdefault(a.action_type, []).append(a)

        if prompt == ActionPrompt.BUILD_INITIAL_SETTLEMENT:
            return max(playable_actions, key=lambda a: self.node_value(state, a.value))
        if prompt == ActionPrompt.BUILD_INITIAL_ROAD:
            return max(playable_actions, key=lambda a: self.road_target_value(state, a.value))
        if prompt == ActionPrompt.MOVE_ROBBER:
            return self.pick_robber(state, playable_actions)
        if prompt == ActionPrompt.DISCARD:
            return self.pick_discard(state, playable_actions)
        if prompt == ActionPrompt.DECIDE_TRADE:
            return by_type.get(ActionType.REJECT_TRADE, playable_actions)[0]
        if prompt == ActionPrompt.DECIDE_ACCEPTEES:
            return by_type.get(ActionType.CANCEL_TRADE, playable_actions)[0]

        # PLAY_TURN
        if state.is_road_building:
            return self.pick_road(game, playable_actions)

        # Knight: before or after rolling
        if ActionType.PLAY_KNIGHT_CARD in by_type:
            robbed = self.robber_on_me(state)
            if robbed or self.KNIGHT_MODE == "aggressive":
                return by_type[ActionType.PLAY_KNIGHT_CARD][0]

        if ActionType.ROLL in by_type:
            return by_type[ActionType.ROLL][0]

        # Other dev cards
        if ActionType.PLAY_ROAD_BUILDING in by_type and (
            self.ROAD_MODE == "longest" or self.wants_road(game)
        ):
            return by_type[ActionType.PLAY_ROAD_BUILDING][0]
        if ActionType.PLAY_YEAR_OF_PLENTY in by_type:
            return self.pick_yop(state, by_type[ActionType.PLAY_YEAR_OF_PLENTY])
        if ActionType.PLAY_MONOPOLY in by_type:
            return self.pick_monopoly(state, by_type[ActionType.PLAY_MONOPOLY])

        # Builds in strategy priority order
        for build in self.PRIORITY:
            acts = by_type.get(ACTION_OF[build])
            if not acts:
                continue
            if build == "ROAD":
                if not self.wants_road(game):
                    continue
                return self.pick_road(game, acts)
            if build == "SETTLEMENT":
                return max(acts, key=lambda a: self.node_value(state, a.value))
            if build == "CITY":
                return self.pick_city(state, acts)
            return acts[0]

        # Bank / port trades toward the top-priority build that is possible
        trade = self.pick_trade(game, by_type.get(ActionType.MARITIME_TRADE, []))
        if trade is not None:
            return trade
        return by_type.get(ActionType.END_TURN, playable_actions)[0]

    # ---------- sub-decisions shared by all strategies ----------
    def pick_city(self, state, acts):
        return max(acts, key=lambda a: sum(state.board.map.node_production[a.value].values()))

    def robber_on_me(self, state):
        tile = state.board.map.land_tiles[state.board.robber_coordinate]
        return any(n in self.my_nodes(state) for n in tile.nodes.values())

    def pick_robber(self, state, actions):
        def score(a):
            coord, victim = a.value
            tile = state.board.map.land_tiles[coord]
            p = proba(tile.number) if tile.number else 0
            s = 0.0
            for n in tile.nodes.values():
                b = state.board.buildings.get(n)
                if b is None:
                    continue
                mult = 2 if b[1] == CITY else 1
                s += p * mult if b[0] != self.color else -2 * p * mult
            return s + (0.01 if victim is not None else 0)
        return max(actions, key=score)

    def target_build(self, game):
        state = game.state
        for build in self.PRIORITY:
            b = state.buildings_by_color[self.color]
            if build == "CITY" and b[SETTLEMENT] and len(b[CITY]) < 4:
                return build
            if build == "SETTLEMENT" and len(b[SETTLEMENT]) < 5 and state.board.buildable_node_ids(self.color):
                return build
            if build == "DEV" and state.development_listdeck:
                return build
            if build == "ROAD" and self.wants_road(game):
                return build
        return None

    def pick_discard(self, state, actions):
        h = self.hand(state)
        need = COST[self.PRIORITY[0]]
        return max(actions, key=lambda a: (h[a.value] - need.get(a.value, 0), -self.WEIGHTS[a.value]))

    def pick_trade(self, game, trades):
        if not trades:
            return None
        build = self.target_build(game)
        if build is None:
            return None
        h = self.hand(game.state)
        need = COST[build]
        deficit = {r: max(0, c - h[r]) for r, c in need.items()}
        if sum(deficit.values()) == 0:
            return None
        best, best_left = None, None
        for a in trades:
            give = [r for r in a.value[:4] if r is not None]
            ask = a.value[4]
            g = give[0]
            if deficit.get(ask, 0) == 0:
                continue
            if h[g] - len(give) < need.get(g, 0):   # don't trade away what the build needs
                continue
            left = h[g] - len(give)
            if best is None or left > best_left:
                best, best_left = a, left
        return best

    def pick_yop(self, state, actions):
        build = None
        for b in self.PRIORITY:
            build = b
            break
        d = self.deficit(state, build)
        def score(a):
            want = dict(d); s = 0
            for r in a.value:
                if want.get(r, 0) > 0:
                    s += 1; want[r] -= 1
                else:
                    s += 0.1 * self.WEIGHTS[r]
            return s
        return max(actions, key=score)

    def pick_monopoly(self, state, actions):
        opp = [c for c in state.colors if c != self.color]
        def score(a):
            return sum(player_num_resource_cards(state, c, a.value) for c in opp) * self.WEIGHTS[a.value]
        return max(actions, key=score)


# =================== The internet strategies ===================

class Balanced(StrategyBot):
    """'Maximise pips, get all 5 resources' — the most common beginner advice."""
    NAME = "Balanced"
    DIVERSITY = 0.06


class OreWheatCity(StrategyBot):
    """'Ore + wheat wins games' — city rush, wood/brick traded for."""
    NAME = "OreWheatCity"
    WEIGHTS = {"WOOD": 0.6, "BRICK": 0.6, "SHEEP": 0.9, "WHEAT": 1.6, "ORE": 1.6}
    PRIORITY = ["CITY", "DEV", "SETTLEMENT", "ROAD"]


class RoadBuilder(StrategyBot):
    """Wood/brick heavy, race for Longest Road and expand fast."""
    NAME = "RoadBuilder"
    WEIGHTS = {"WOOD": 1.6, "BRICK": 1.6, "SHEEP": 0.9, "WHEAT": 1.0, "ORE": 0.5}
    PRIORITY = ["SETTLEMENT", "ROAD", "CITY", "DEV"]
    ROAD_MODE = "longest"


class DevCardSpam(StrategyBot):
    """Settle only on sheep/wheat/ore, buy dev cards, play knights aggressively -> Largest Army."""
    NAME = "DevCardSpam"
    WEIGHTS = {"WOOD": 0.3, "BRICK": 0.3, "SHEEP": 1.5, "WHEAT": 1.5, "ORE": 1.5}
    PRIORITY = ["DEV", "CITY", "SETTLEMENT", "ROAD"]
    KNIGHT_MODE = "aggressive"


class PortMonoculture(StrategyBot):
    """Stack one resource on great numbers, grab its 2:1 port, trade for everything else."""
    NAME = "PortMonoculture"
    PORT_MULT = 6.0
    DIVERSITY = 0.0

    def decide(self, game, playable_actions):
        if not hasattr(self, "_focus_game") or self._focus_game != game.id:
            # pick the resource with the most pips on the board that also has a 2:1 port
            m = game.state.board.map
            pips = {r: 0.0 for r in RES}
            for t in m.land_tiles.values():
                if t.resource:
                    pips[t.resource] += proba(t.number)
            ports = {r for r in m.port_nodes if r is not None}
            focus = max((r for r in RES if r in ports), key=lambda r: pips[r])
            self.WEIGHTS = {r: (2.2 if r == focus else 0.8) for r in RES}
            self._focus_game = game.id
        return super().decide(game, playable_actions)


ALL_STRATEGIES = [Balanced, OreWheatCity, RoadBuilder, DevCardSpam, PortMonoculture]


# ---------- ablations of the winner ----------
class B_NoDiversity(Balanced):
    NAME = "B_NoDiversity"; DIVERSITY = 0.0
class B_HighDiversity(Balanced):
    NAME = "B_HighDiversity"; DIVERSITY = 0.12
class B_AggroKnights(Balanced):
    NAME = "B_AggroKnights"; KNIGHT_MODE = "aggressive"
class B_LongestRoad(Balanced):
    NAME = "B_LongestRoad"; ROAD_MODE = "longest"
class B_WheatTilt(Balanced):
    NAME = "B_WheatTilt"; WEIGHTS = {"WOOD": 1.0, "BRICK": 1.0, "SHEEP": 0.9, "WHEAT": 1.3, "ORE": 1.15}
class B_DevFirst(Balanced):
    NAME = "B_DevFirst"; PRIORITY = ["CITY", "DEV", "SETTLEMENT", "ROAD"]

ALL_STRATEGIES += [B_NoDiversity, B_HighDiversity, B_AggroKnights, B_LongestRoad, B_WheatTilt, B_DevFirst]


# ---------- r/boardgames thread claims (each a tweak on Balanced) ----------
from catanatron.models.board import STATIC_GRAPH

def _initial(state):
    return state.current_prompt == ActionPrompt.BUILD_INITIAL_SETTLEMENT

class R_NumberSpread(Balanced):
    """huron223 / Obligatory-Reference: diversify NUMBERS, not just resources."""
    NAME = "R_NumberSpread"
    def node_value(self, state, node):
        v = super().node_value(state, node)
        m = state.board.map
        mine = {t.number for n in self.my_nodes(state) for t in m.adjacent_tiles[n] if t.number}
        for t in m.adjacent_tiles[node]:
            if t.number:
                v += 0.02 if t.number not in mine else -0.02
        return v

class R_Six8(Balanced):
    """Worthyness: make sure at least one starting settlement touches a 6/8."""
    NAME = "R_Six8"
    def node_value(self, state, node):
        v = super().node_value(state, node)
        if _initial(state):
            m = state.board.map
            have = any(t.number in (6, 8) for n in self.my_nodes(state) for t in m.adjacent_tiles[n])
            if not have and any(t.number in (6, 8) for t in m.adjacent_tiles[node]):
                v += 0.05
        return v

class R_LowSheep(Balanced):
    """frischkase / PlaidcladDad: sheep is the least useful, forgo it."""
    NAME = "R_LowSheep"
    WEIGHTS = {"WOOD": 1.0, "BRICK": 1.0, "SHEEP": 0.6, "WHEAT": 1.0, "ORE": 1.0}

class R_WoodBrickSecond(Balanced):
    """Pilam69: second settlement on wood+brick to jumpstart the 3rd settlement."""
    NAME = "R_WoodBrickSecond"
    def node_value(self, state, node):
        v = super().node_value(state, node)
        if _initial(state) and len(self.my_nodes(state)) == 1:
            p = state.board.map.node_production[node]
            v += 0.5 * (p.get("WOOD", 0) + p.get("BRICK", 0))
        return v

class R_Blocker(Balanced):
    """Pilam69: limit opponents' resources at placement (deny their best spot)."""
    NAME = "R_Blocker"
    def node_value(self, state, node):
        v = super().node_value(state, node)
        if _initial(state):
            prod = state.board.map.node_production
            cand = set(state.board.board_buildable_ids)
            before = max(sum(prod[n].values()) for n in cand)
            after_set = cand - {node} - set(STATIC_GRAPH.neighbors(node))
            after = max((sum(prod[n].values()) for n in after_set), default=0)
            v += 0.5 * (before - after)
        return v

class R_Counter(Balanced):
    """stolksdorf: play the strategy your opponent ISN'T playing."""
    NAME = "R_Counter"
    def node_value(self, state, node):
        if _initial(state):
            opp = [c for c in state.colors if c != self.color][0]
            op = {r: 0.0 for r in RES}
            for n in state.buildings_by_color[opp][SETTLEMENT]:
                for r, p in state.board.map.node_production[n].items():
                    op[r] += p
            if op["ORE"] + op["WHEAT"] > op["WOOD"] + op["BRICK"]:
                self.WEIGHTS = {"WOOD": 1.4, "BRICK": 1.4, "SHEEP": 1.0, "WHEAT": 1.0, "ORE": 0.8}
            elif op["ORE"] + op["WHEAT"] < op["WOOD"] + op["BRICK"]:
                self.WEIGHTS = {"WOOD": 0.8, "BRICK": 0.8, "SHEEP": 1.0, "WHEAT": 1.4, "ORE": 1.4}
            else:
                self.WEIGHTS = {r: 1.0 for r in RES}
        return super().node_value(state, node)

class R_3to1Port(Balanced):
    """Worthyness: generic 3:1 ports are underrated."""
    NAME = "R_3to1Port"
    def node_value(self, state, node):
        v = super().node_value(state, node)
        if node in state.board.map.port_nodes.get(None, set()):
            v += 0.06
        return v

ALL_STRATEGIES += [R_NumberSpread, R_Six8, R_LowSheep, R_WoodBrickSecond, R_Blocker, R_Counter, R_3to1Port]


# ---------- claims from the scraped articles / r/Catan / NYC champion guide ----------
from catanatron.state_functions import get_actual_victory_points

def _opp(state, color):
    return [c for c in state.colors if c != color][0]

def _prod_of(state, color):
    prod = {r: 0.0 for r in RES}
    m = state.board.map
    for kind, mult in ((SETTLEMENT, 1), (CITY, 2)):
        for n in state.buildings_by_color[color][kind]:
            for r, p in m.node_production[n].items():
                prod[r] += mult * p
    return prod

class Balanced2(Balanced):
    """Identical clone, for the seat-fairness check."""
    NAME = "Balanced2"

class S_ProductionKing(Balanced):
    """SinlessDesires: '4 resources with better production beat all 5'. Halve diversity bonus."""
    NAME = "S_ProductionKing"; DIVERSITY = 0.03

class S_HybridOWSW(Balanced):
    """SinlessDesires: hybrid ore/wheat/sheep + wood."""
    NAME = "S_HybridOWSW"
    WEIGHTS = {"WOOD": 1.1, "BRICK": 0.6, "SHEEP": 1.2, "WHEAT": 1.3, "ORE": 1.3}

class S_SameNumberPair(Balanced):
    """Euphoric_Coffee / hexagamers: wood+brick (or ore+wheat) on the SAME number."""
    NAME = "S_SameNumberPair"
    def node_value(self, state, node):
        v = super().node_value(state, node)
        tiles = [t for t in state.board.map.adjacent_tiles[node] if t.number]
        for a, b in (("WOOD", "BRICK"), ("ORE", "WHEAT")):
            na = {t.number for t in tiles if t.resource == a}
            nb = {t.number for t in tiles if t.resource == b}
            if na & nb:
                v += 0.03
        return v

class S_RobberResilient(Balanced):
    """Rempton: don't rely on one great tile at a settlement (robber magnet)."""
    NAME = "S_RobberResilient"
    def node_value(self, state, node):
        v = super().node_value(state, node)
        ps = [proba(t.number) for t in state.board.map.adjacent_tiles[node] if t.number]
        if ps:
            v -= 0.3 * (max(ps) - sum(ps) / len(ps))
        return v

class S_CoastalRoad(Balanced):
    """SinlessDesires / HollowDakota: point starting roads toward the coast / a port."""
    NAME = "S_CoastalRoad"
    def road_target_value(self, state, edge):
        v = super().road_target_value(state, edge)
        if state.current_prompt == ActionPrompt.BUILD_INITIAL_ROAD:
            global DIST
            ports = set().union(*state.board.map.port_nodes.values()) & set(state.board.board_buildable_ids)
            if ports:
                d = min(min(DIST[edge[0]][n], DIST[edge[1]][n]) for n in ports)
                v += 0.04 * (0.5 ** d)
        return v

class S_CitySmart(Balanced):
    """TheUnEven: put the first city where it speeds up the NEXT city (ore/wheat)."""
    NAME = "S_CitySmart"
    def pick_city(self, state, acts):
        m = state.board.map
        return max(acts, key=lambda a: 2 * (m.node_production[a.value].get("ORE", 0) + m.node_production[a.value].get("WHEAT", 0))
                   + sum(m.node_production[a.value].values()))

class S_RobBrickEarly(Balanced):
    """HollowDakota: early robber goes on brick (only 3 brick hexes)."""
    NAME = "S_RobBrickEarly"
    def pick_robber(self, state, actions):
        early = get_actual_victory_points(state, _opp(state, self.color)) < 5
        base = super().pick_robber
        def score(a):
            coord, victim = a.value
            tile = state.board.map.land_tiles[coord]
            s = _robber_score(self, state, a)
            return s * (1.5 if early and tile.resource == "BRICK" else 1.0)
        return max(actions, key=score)

class S_RobNeed(Balanced):
    """Lootthatbody: rob the tile that is the opponent's ONLY/main source of a resource."""
    NAME = "S_RobNeed"
    def pick_robber(self, state, actions):
        opp = _opp(state, self.color)
        op = _prod_of(state, opp)
        def score(a):
            coord, _ = a.value
            tile = state.board.map.land_tiles[coord]
            s = _robber_score(self, state, a)
            if tile.resource and op[tile.resource] > 0 and tile.number:
                from_tile = sum((2 if b[1] == CITY else 1) * proba(tile.number)
                                for n in tile.nodes.values() for b in [state.board.buildings.get(n)]
                                if b and b[0] == opp)
                s *= 1 + from_tile / op[tile.resource]
            return s
        return max(actions, key=score)

class S_CutOff(Balanced):
    """NYC champion tip #3: prioritise contested spots the opponent is about to reach."""
    NAME = "S_CutOff"
    def node_value(self, state, node):
        v = super().node_value(state, node)
        if state.current_prompt == ActionPrompt.PLAY_TURN:
            if node in state.board.buildable_node_ids(_opp(state, self.color)):
                v += 0.04
        return v

class S_YopLeast(Balanced):
    """NYC champion tip #6: Year of Plenty for the resources you produce least."""
    NAME = "S_YopLeast"
    def pick_yop(self, state, actions):
        mine = self.my_production(state)
        return max(actions, key=lambda a: -sum(mine[r] for r in a.value))

def _robber_score(bot, state, a):
    coord, victim = a.value
    tile = state.board.map.land_tiles[coord]
    p = proba(tile.number) if tile.number else 0
    s = 0.0
    for n in tile.nodes.values():
        b = state.board.buildings.get(n)
        if b is None:
            continue
        mult = 2 if b[1] == CITY else 1
        s += p * mult if b[0] != bot.color else -2 * p * mult
    return s + (0.01 if victim is not None else 0)

ALL_STRATEGIES += [Balanced2, S_ProductionKing, S_HybridOWSW, S_SameNumberPair, S_RobberResilient,
                   S_CoastalRoad, S_CitySmart, S_RobBrickEarly, S_RobNeed, S_CutOff, S_YopLeast]
