"""Search primitives for the agent: fast state copies, chance outcomes, F's value, and features.

Everything here works on a catanatron State (the copy the harness hands us, with the opponent's
hidden development cards already redrawn). Nothing here mutates the state it is given.

Speed matters: the clock gives about 12.5 ms per decision on the scoring CPU, and the engine's own
Game.copy() pickles and deep-copies, so we copy by hand and skip move generation at leaves.
"""
from collections import defaultdict

from catanatron.apply_action import apply_action
from catanatron.models.board import STATIC_GRAPH, Board
from catanatron.models.enums import CITY, SETTLEMENT, ActionRecord, ActionType
from catanatron.models.map import number_probability
from catanatron.state import State

RES = ("WOOD", "BRICK", "SHEEP", "WHEAT", "ORE")
RI = {r: i for i, r in enumerate(RES)}
DEVS = ("KNIGHT", "VICTORY_POINT", "ROAD_BUILDING", "YEAR_OF_PLENTY", "MONOPOLY")
DEV_DECK = {"KNIGHT": 14, "VICTORY_POINT": 5, "ROAD_BUILDING": 2, "YEAR_OF_PLENTY": 2,
            "MONOPOLY": 2}
NEIGHBORS = {n: tuple(STATIC_GRAPH.neighbors(n)) for n in STATIC_GRAPH.nodes}
VARIETY = 4 * 2.778 / 100          # F's bonus per resource type produced
DICE = [(s, number_probability(s)) for s in range(2, 13)]


class MapInfo:
    """Static per-board tables. The map never changes during a game."""

    def __init__(self, m):
        self.map = m
        self.node_tiles = {}      # node -> ((tile_id, resource_index, proba), ...) resource tiles
        self.node_total = {}      # node -> total production, robber ignored
        self.node_tile_ids = {}   # node -> ids of all adjacent land tiles (desert included)
        for n, tiles in m.adjacent_tiles.items():
            self.node_tiles[n] = tuple((t.id, RI[t.resource], number_probability(t.number))
                                       for t in tiles if t.resource is not None)
            self.node_total[n] = sum(m.node_production[n].values())
            self.node_tile_ids[n] = tuple(t.id for t in tiles)
        self.coord_tile_id = {c: t.id for c, t in m.land_tiles.items()}
        self.port_nodes = {r: frozenset(ns) for r, ns in m.port_nodes.items()}


_INFO = {}


def map_info(state):
    m = state.board.map
    info = _INFO.get(id(m))
    if info is None or info.map is not m:
        if len(_INFO) > 8:
            _INFO.clear()
        info = _INFO[id(m)] = MapInfo(m)
    return info


# ---------------------------------------------------------------- copies and transitions
def _copy_bbc(d):
    nd = defaultdict(list)
    for k, v in d.items():
        nd[k] = v.copy()
    return nd


def copy_state(st):
    """State.copy() without pickle or deepcopy. action_records starts empty: the engine only ever
    appends to it, never reads it, so search copies do not need the history."""
    s = State.__new__(State)
    s.players = st.players
    s.discard_limit = st.discard_limit
    s.friendly_robber = st.friendly_robber
    b = st.board
    nb = Board.__new__(Board)
    nb.map = b.map
    nb.buildings = b.buildings.copy()
    nb.roads = b.roads.copy()
    cc = defaultdict(list)
    for c, comps in b.connected_components.items():
        cc[c] = [set(x) for x in comps]
    nb.connected_components = cc
    nb.board_buildable_ids = b.board_buildable_ids.copy()
    nb.road_lengths = b.road_lengths.copy()
    nb.road_color = b.road_color
    nb.road_length = b.road_length
    nb.robber_coordinate = b.robber_coordinate
    nb.buildable_subgraph = b.buildable_subgraph
    # Cached lists and sets are replaced, never mutated in place, so sharing them is safe.
    nb.buildable_edges_cache = dict(b.buildable_edges_cache)
    nb.player_port_resources_cache = dict(b.player_port_resources_cache)
    s.board = nb
    s.player_state = st.player_state.copy()
    s.color_to_index = st.color_to_index
    s.colors = st.colors
    s.resource_freqdeck = st.resource_freqdeck.copy()
    s.development_listdeck = st.development_listdeck.copy()
    s.buildings_by_color = {c: _copy_bbc(d) for c, d in st.buildings_by_color.items()}
    s.action_records = []
    s.num_turns = st.num_turns
    s.current_player_index = st.current_player_index
    s.current_turn_index = st.current_turn_index
    s.current_prompt = st.current_prompt
    s.is_initial_build_phase = st.is_initial_build_phase
    s.is_discarding = st.is_discarding
    s.discard_counts = st.discard_counts.copy()
    s.is_moving_knight = st.is_moving_knight
    s.is_road_building = st.is_road_building
    s.free_roads_available = st.free_roads_available
    s.is_resolving_trade = st.is_resolving_trade
    s.current_trade = st.current_trade
    s.acceptees = st.acceptees
    return s


def after(state, action, record=None):
    s = copy_state(state)
    apply_action(s, action, record)
    return s


def unseen_dev_counts(state, me):
    """Development cards `me` has not seen: the deck plus the opponent's unplayed cards, as a
    multiset. Computed from public counts, so it is the same in every sampled world."""
    ps = state.player_state
    i = state.color_to_index[me]
    j = 1 - i
    out = {}
    for d in DEVS:
        seen = ps[f"P{i}_{d}_IN_HAND"] + ps.get(f"P{i}_PLAYED_{d}", 0) + ps.get(f"P{j}_PLAYED_{d}", 0)
        out[d] = max(DEV_DECK[d] - seen, 0)
    return out


def outcomes(state, action, me):
    """[(probability, successor state)] for an action, enumerating its random results.

    Steals are weighted by the victim's exact hand, development cards by the unseen pile. A roll is
    not enumerated here (the caller decides how to treat it)."""
    t = action.action_type
    if t == ActionType.MOVE_ROBBER and action.value[1] is not None:
        victim = action.value[1]
        k = f"P{state.color_to_index[victim]}_"
        hand = [(r, state.player_state[k + r + "_IN_HAND"]) for r in RES]
        total = sum(c for _, c in hand)
        if total == 0:
            return [(1.0, after(state, action))]
        return [(c / total, after(state, action, ActionRecord(action, r))) for r, c in hand if c]
    if t == ActionType.BUY_DEVELOPMENT_CARD:
        pile = unseen_dev_counts(state, me)
        total = sum(pile.values())
        res = []
        for d, c in pile.items():
            if c == 0:
                continue
            s = copy_state(state)
            if d not in s.development_listdeck:
                # This world dealt every card of type d to the opponent; give it back to the deck.
                s.development_listdeck.append(d)
            apply_action(s, action, ActionRecord(action, d))
            res.append((c / total, s))
        if not res:
            return [(1.0, after(state, action))]
        return res
    return [(1.0, after(state, action))]


# ---------------------------------------------------------------- shared measurements
def eff_production(state, color, info, robber_tid):
    """Expected cards per roll by resource, settlements x1 and cities x2, robber tile excluded."""
    p = [0.0, 0.0, 0.0, 0.0, 0.0]
    bbc = state.buildings_by_color[color]
    nt = info.node_tiles
    for n in bbc.get(SETTLEMENT, ()):
        for tid, ri, pr in nt[n]:
            if tid != robber_tid:
                p[ri] += pr
    for n in bbc.get(CITY, ()):
        for tid, ri, pr in nt[n]:
            if tid != robber_tid:
                p[ri] += 2 * pr
    return p


def reach(state, color, info):
    """F's reachability: production of owned-or-buildable nodes in our road network (level 0) and
    one road further (level 1), and the number of buildable nodes in the network."""
    board = state.board
    bb = board.board_buildable_ids
    zero = set()
    for comp in board.connected_components.get(color, ()):
        zero |= comp
    bbc = state.buildings_by_color[color]
    owned = set(bbc.get(SETTLEMENT, ()))
    owned.update(bbc.get(CITY, ()))
    nt = info.node_total
    buildings = board.buildings
    roads = board.roads
    lvl1 = set(zero)
    for n in zero:
        b = buildings.get(n)
        if b is not None and b[0] != color:
            continue
        for nb in NEIGHBORS[n]:
            rc = roads.get((n, nb))
            if rc is None or rc == color:
                lvl1.add(nb)
    r0 = 0.0
    nbuild = 0
    for n in zero:
        if n in bb:
            nbuild += 1
            r0 += nt[n]
        elif n in owned:
            r0 += nt[n]
    r1 = 0.0
    for n in lvl1:
        if n in bb or n in owned:
            r1 += nt[n]
    return r0, r1, nbuild


def f_value(state, color, info=None):
    """catanatron's base_fn with DEFAULT_WEIGHTS (the value function of F), re-implemented."""
    info = info or map_info(state)
    idx = state.color_to_index[color]
    other = state.colors[1 - idx]
    k = f"P{idx}_"
    ps = state.player_state
    robber_tid = info.coord_tile_id[state.board.robber_coordinate]
    pm = eff_production(state, color, info, robber_tid)
    po = eff_production(state, other, info, robber_tid)
    production = sum(pm) + VARIETY * sum(1 for x in pm if x != 0)
    enemy = sum(po)
    _, r1, nbuild = reach(state, color, info)
    wood, brick, sheep, wheat, ore = (ps[k + r + "_IN_HAND"] for r in RES)
    dcity = (max(2 - wheat, 0) + max(3 - ore, 0)) / 5.0
    dsett = (max(1 - wheat, 0) + max(1 - sheep, 0) + max(1 - brick, 0) + max(1 - wood, 0)) / 4.0
    synergy = (2 - dcity - dsett) / 2
    nhand = wood + brick + sheep + wheat + ore
    bbc = state.buildings_by_color[color]
    tiles = set()
    for n in bbc.get(SETTLEMENT, ()):
        tiles.update(info.node_tile_ids[n])
    for n in bbc.get(CITY, ()):
        tiles.update(info.node_tile_ids[n])
    lrl = ps[k + "LONGEST_ROAD_LENGTH"]
    ndev = sum(ps[k + d + "_IN_HAND"] for d in DEVS)
    return float(ps[k + "VICTORY_POINTS"] * 3e14 + production * 1e8 - enemy * 1e8 + r1 * 1e4
                 + synergy * 1e2 + nbuild * 1e3 + len(tiles) + nhand + (-5 if nhand > 7 else 0)
                 + lrl * (10 if nbuild == 0 else 0.1) + ndev * 10
                 + ps[k + "PLAYED_KNIGHT"] * 10.1)


# ---------------------------------------------------------------- features for a learned value
BASE_FEATURES = [
    "vp_me", "vp_op", "vpdiff", "opdev",
    "prod_me", "prod_op", "var_me", "var_op",
    "p_wood", "p_brick", "p_sheep", "p_wheat", "p_ore",
    "q_wood", "q_brick", "q_sheep", "q_wheat", "q_ore",
    "reach1_me", "reach1_op", "nbuild_me", "nbuild_op",
    "h_wood", "h_brick", "h_sheep", "h_wheat", "h_ore", "hand_me", "hand_op",
    "synergy", "over7_me", "over7_op",
    "dev_knight", "dev_prog", "kn_me", "kn_op", "army_me", "army_op",
    "road_me", "road_op", "rlen_me", "rlen_op", "rlen_diff",
    "sett_me", "city_me", "sett_op", "city_op", "roads_me",
    "port3", "port2prod",
    "turn_rolled", "turn_unrolled", "aff_city", "aff_sett", "aff_dev", "aff_road",
    "bankdev", "robbed_me", "robbed_op", "progress",
    "o_wood", "o_brick", "o_sheep", "o_wheat", "o_ore", "oaff_city", "oaff_sett", "oaff_dev",
    "near_me", "near_op", "prod_left_me", "prod_left_op",
]
# Computed from the base features alone (see derived), so data saved with BASE_FEATURES can be
# extended without replaying games.
DERIVED_FEATURES = ["disc_me", "disc_op"]
# vbot additions, appended so that weights fitted on the first 74 features remain a valid prefix.
EXTRA_FEATURES = ["spot0_me", "spot1_me", "spot0_op", "spot1_op", "rob_loss_me", "rob_loss_op",
                  "op_hidden_vp", "nums_me", "conc_me"]
FEATURES = BASE_FEATURES + DERIVED_FEATURES + EXTRA_FEATURES
NF = len(FEATURES)
_HM, _HO = BASE_FEATURES.index("hand_me"), BASE_FEATURES.index("hand_op")
_TR, _TU = BASE_FEATURES.index("turn_rolled"), BASE_FEATURES.index("turn_unrolled")


def derived(f):
    """Expected cards lost to a 7 before the holder can next spend them. After we end our turn the
    opponent rolls and then we roll before building: P(at least one 7) = 11/36. Mid-turn, after our
    roll, we can still spend, so our risk is 0 there."""
    tr, tu = f[_TR], f[_TU]
    p_me = 0.0 if tr else (1 / 6 if tu else 11 / 36)
    p_op = 1 / 6 if tr else (11 / 36 if tu else 1 / 6)
    hm, ho = f[_HM], f[_HO]
    return [p_me * (hm // 2) if hm > 7 else 0.0, p_op * (ho // 2) if ho > 7 else 0.0]


# Feature groups, so that a search over a few scale factors can shift the value's strategic emphasis
# while keeping the fitted structure inside each group (mnm.tools.race).
FEATURE_GROUPS = {
    "vp": ["vp_me", "vp_op", "vpdiff", "near_me", "near_op"],
    "prod": ["prod_me", "prod_op", "var_me", "var_op", "p_wood", "p_brick", "p_sheep", "p_wheat",
             "p_ore", "q_wood", "q_brick", "q_sheep", "q_wheat", "q_ore", "reach1_me",
             "reach1_op", "nbuild_me", "nbuild_op", "prod_left_me", "prod_left_op", "port3",
             "port2prod", "robbed_me", "robbed_op"],
    "build": ["sett_me", "city_me", "sett_op", "city_op", "roads_me"],
    "dev": ["opdev", "dev_knight", "dev_prog", "kn_me", "kn_op", "army_me", "army_op", "aff_dev",
            "bankdev"],
    "road": ["road_me", "road_op", "rlen_me", "rlen_op", "rlen_diff"],
    "hand": ["h_wood", "h_brick", "h_sheep", "h_wheat", "h_ore", "hand_me", "hand_op", "synergy",
             "over7_me", "over7_op", "aff_city", "aff_sett", "aff_road", "o_wood", "o_brick",
             "o_sheep", "o_wheat", "o_ore", "oaff_city", "oaff_sett", "oaff_dev"],
}
GROUP_OF = {f: g for g, fs in FEATURE_GROUPS.items() for f in fs}

_VPM, _VPO = BASE_FEATURES.index("vp_me"), BASE_FEATURES.index("vp_op")


def phase(f):
    """Game phase in [0, 1]: points on the board, ours plus the opponent's visible ones, over 20."""
    return min((f[_VPM] + f[_VPO]) / 20.0, 1.0)


def phase_np(X):
    import numpy as np
    return np.minimum((X[:, _VPM] + X[:, _VPO]) / 20.0, 1.0)


def derived_np(X):
    """derived() for a matrix of base features."""
    import numpy as np
    tr, tu, hm, ho = X[:, _TR], X[:, _TU], X[:, _HM], X[:, _HO]
    p_me = np.where(tr > 0, 0.0, np.where(tu > 0, 1 / 6, 11 / 36))
    p_op = np.where(tr > 0, 1 / 6, np.where(tu > 0, 11 / 36, 1 / 6))
    d_me = np.where(hm > 7, p_me * np.floor(hm / 2), 0.0)
    d_op = np.where(ho > 7, p_op * np.floor(ho / 2), 0.0)
    return np.stack([d_me, d_op], 1)


def features(state, me, info=None):
    """A vector describing `state` from `me`'s seat, using only what `me` can see."""
    info = info or map_info(state)
    i = state.color_to_index[me]
    j = 1 - i
    op = state.colors[j]
    k, o = f"P{i}_", f"P{j}_"
    ps = state.player_state
    robber_tid = info.coord_tile_id[state.board.robber_coordinate]
    pm = eff_production(state, me, info, robber_tid)
    po = eff_production(state, op, info, robber_tid)
    _, r1m, nbm, s0m, s1m = reach_spots(state, me, info)
    _, r1o, nbo, s0o, s1o = reach_spots(state, op, info)
    hm = [ps[k + r + "_IN_HAND"] for r in RES]
    hand_me = sum(hm)
    hand_op = sum(ps[o + r + "_IN_HAND"] for r in RES)
    wood, brick, sheep, wheat, ore = hm
    dcity = (max(2 - wheat, 0) + max(3 - ore, 0)) / 5.0
    dsett = (max(1 - wheat, 0) + max(1 - sheep, 0) + max(1 - brick, 0) + max(1 - wood, 0)) / 4.0
    vp_me = ps[k + "ACTUAL_VICTORY_POINTS"]
    vp_op = ps[o + "VICTORY_POINTS"]
    opdev = sum(ps[o + d + "_IN_HAND"] for d in DEVS)
    bbm = state.buildings_by_color[me]
    bbo = state.buildings_by_color[op]
    ports = state.board.get_player_port_resources(me)
    port2 = sum(pm[RI[r]] for r in ports if r is not None)
    my_move = 1.0 if state.colors[state.current_player_index] == me else 0.0
    rolled = 1.0 if ps[k + "HAS_ROLLED"] else 0.0
    robbed_me = robbed_op = 0.0
    tile = state.board.map.land_tiles[state.board.robber_coordinate]
    for n in tile.nodes.values():
        b = state.board.buildings.get(n)
        if b is not None:
            w = 2.0 if b[1] == CITY else 1.0
            if b[0] == me:
                robbed_me += w
            else:
                robbed_op += w
    n_sett_me = len(bbm.get(SETTLEMENT, ()))
    n_city_me = len(bbm.get(CITY, ()))
    can_settle = nbm > 0 and ps[k + "SETTLEMENTS_AVAILABLE"] > 0
    oh = [ps[o + r + "_IN_HAND"] for r in RES]
    o_can_settle = nbo > 0 and ps[o + "SETTLEMENTS_AVAILABLE"] > 0
    deck_left = len(state.development_listdeck)
    prod_me, prod_op = sum(pm), sum(po)
    base = [
        vp_me, vp_op, vp_me - vp_op, opdev,
        sum(pm), sum(po), sum(1 for x in pm if x), sum(1 for x in po if x),
        pm[0], pm[1], pm[2], pm[3], pm[4],
        po[0], po[1], po[2], po[3], po[4],
        r1m, r1o, nbm, nbo,
        wood, brick, sheep, wheat, ore, hand_me, hand_op,
        (2 - dcity - dsett) / 2, max(hand_me - 7, 0), max(hand_op - 7, 0),
        ps[k + "KNIGHT_IN_HAND"],
        ps[k + "ROAD_BUILDING_IN_HAND"] + ps[k + "YEAR_OF_PLENTY_IN_HAND"] + ps[k + "MONOPOLY_IN_HAND"],
        ps[k + "PLAYED_KNIGHT"], ps[o + "PLAYED_KNIGHT"],
        float(ps[k + "HAS_ARMY"]), float(ps[o + "HAS_ARMY"]),
        float(ps[k + "HAS_ROAD"]), float(ps[o + "HAS_ROAD"]),
        ps[k + "LONGEST_ROAD_LENGTH"], ps[o + "LONGEST_ROAD_LENGTH"],
        ps[k + "LONGEST_ROAD_LENGTH"] - ps[o + "LONGEST_ROAD_LENGTH"],
        n_sett_me, n_city_me, len(bbo.get(SETTLEMENT, ())), len(bbo.get(CITY, ())),
        15 - ps[k + "ROADS_AVAILABLE"],
        1.0 if None in ports else 0.0, port2,
        my_move * rolled, my_move * (1.0 - rolled),
        my_move * (wheat >= 2 and ore >= 3 and n_sett_me > 0 and ps[k + "CITIES_AVAILABLE"] > 0),
        my_move * (wood >= 1 and brick >= 1 and sheep >= 1 and wheat >= 1 and can_settle),
        my_move * (sheep >= 1 and wheat >= 1 and ore >= 1 and deck_left > 0),
        my_move * (wood >= 1 and brick >= 1),
        deck_left, robbed_me, robbed_op,
        min(state.num_turns, 200) / 100.0,
        oh[0], oh[1], oh[2], oh[3], oh[4],
        float(oh[3] >= 2 and oh[4] >= 3 and len(bbo.get(SETTLEMENT, ())) > 0),
        float(oh[0] >= 1 and oh[1] >= 1 and oh[2] >= 1 and oh[3] >= 1 and o_can_settle),
        float(oh[2] >= 1 and oh[3] >= 1 and oh[4] >= 1 and deck_left > 0),
        max(vp_me - 6, 0) ** 2, max(vp_op - 6, 0) ** 2,
        prod_me * max(10 - vp_me, 0), prod_op * max(10 - vp_op, 0),
    ]
    # ---- vbot extras
    pm_all = eff_production(state, me, info, -1)
    po_all = eff_production(state, op, info, -1)
    unseen = unseen_dev_counts(state, me)
    n_unseen = sum(unseen.values())
    hidden_vp = opdev * unseen["VICTORY_POINT"] / n_unseen if n_unseen else 0.0
    by_number = {}
    for n in bbm.get(SETTLEMENT, ()):
        for t in info.map.adjacent_tiles[n]:
            if t.resource is not None:
                by_number[t.number] = by_number.get(t.number, 0.0) + number_probability(t.number)
    for n in bbm.get(CITY, ()):
        for t in info.map.adjacent_tiles[n]:
            if t.resource is not None:
                by_number[t.number] = by_number.get(t.number, 0.0) + 2 * number_probability(t.number)
    tot = sum(by_number.values())
    conc = max(by_number.values()) / tot if tot else 0.0
    extra = [s0m, s1m, s0o, s1o, sum(pm_all) - prod_me, sum(po_all) - prod_op, hidden_vp,
             float(len(by_number)), conc]
    return base + derived(base) + extra


def reach_spots(state, color, info):
    """reach() plus the best settlement spot (total production) open in our road network now
    (spot0) and one road further out (spot1)."""
    board = state.board
    bb = board.board_buildable_ids
    zero = set()
    for comp in board.connected_components.get(color, ()):
        zero |= comp
    bbc = state.buildings_by_color[color]
    owned = set(bbc.get(SETTLEMENT, ()))
    owned.update(bbc.get(CITY, ()))
    nt = info.node_total
    buildings = board.buildings
    roads = board.roads
    lvl1 = set(zero)
    for n in zero:
        b = buildings.get(n)
        if b is not None and b[0] != color:
            continue
        for nb in NEIGHBORS[n]:
            rc = roads.get((n, nb))
            if rc is None or rc == color:
                lvl1.add(nb)
    r0 = 0.0
    nbuild = 0
    spot0 = 0.0
    for n in zero:
        if n in bb:
            nbuild += 1
            r0 += nt[n]
            if nt[n] > spot0:
                spot0 = nt[n]
        elif n in owned:
            r0 += nt[n]
    r1 = 0.0
    spot1 = 0.0
    for n in lvl1:
        if n in bb:
            r1 += nt[n]
            if nt[n] > spot1:
                spot1 = nt[n]
        elif n in owned:
            r1 += nt[n]
    return r0, r1, nbuild, spot0, spot1
