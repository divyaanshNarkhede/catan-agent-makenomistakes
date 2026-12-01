"""Opening placement for obot: a snake-draft lookahead over the initial settlements.

Entry point for any bot:

    from ob_opening import Opening
    opening = Opening(params)                         # once, in Agent.__init__
    i = opening.choose(state, me, playable_actions, cpu_left)   # in decide, during the opening
    # i is an index into playable_actions, or None to let the bot decide itself

Model. In 2 players the order is P1 S1 R1, P2 S1 R1, P2 S2 R2, P1 S2 R2. Only settlements interact
(a settlement removes its node and the neighbours from everybody's choices; roads block nothing in
the opening), so the draft is simulated on a light board model: the set of open nodes and each
node's production per resource. The opponent is modelled as F's greedy pick, which in the opening is
argmax(production + 4 * 2.778% per resource type) over open nodes, lowest node id on ties; this is
exactly what F's value function ranks first there (its other terms are 1e4 times smaller).

Our candidate is scored by a configuration score of the finished draft (our two settlements against
the opponent's two): "f" is F's own criterion (our production + variety - theirs), "lin" is a linear
score over richer features (ports, complementarity, numbers, expansion room), with weights either
hand-set or fitted to game outcomes by ob_train.py.
"""
import json
import os

from catanatron.models.board import STATIC_GRAPH
from catanatron.models.enums import ActionType, SETTLEMENT
from catanatron.models.map import number_probability

# Self-contained on purpose (no ob_core import), so this file plus its weights JSON can be dropped
# into any bot's folder.
RES = ("WOOD", "BRICK", "SHEEP", "WHEAT", "ORE")
RI = {r: i for i, r in enumerate(RES)}
NEIGHBORS = {n: tuple(STATIC_GRAPH.neighbors(n)) for n in STATIC_GRAPH.nodes}
VARIETY = 4 * 2.778 / 100          # F's bonus per resource type produced

# Features of one side's finished opening, used by the "lin" score as (mine - opponent's).
OPEN_FEATURES = [
    "p_wood", "p_brick", "p_sheep", "p_wheat", "p_ore", "prod", "variety",
    "numbers", "max_tile", "port3", "port2_syn", "port2_any",
    "c_road", "c_city", "c_dev", "exp_best", "exp_cnt", "exp_best2",
]


class BoardModel:
    """Static tables for one board."""

    def __init__(self, m):
        self.map = m
        self.nodes = sorted(m.land_nodes)
        land = set(self.nodes)
        self.prod, self.numbers, self.tiles = {}, {}, {}
        for n in self.nodes:
            v = [0.0] * 5
            nums, ts = [], []
            for t in m.adjacent_tiles[n]:
                if t.resource is None:
                    continue
                p = number_probability(t.number)
                v[RI[t.resource]] += p
                nums.append(t.number)
                ts.append((t.id, p))
            self.prod[n] = tuple(v)
            self.numbers[n] = tuple(nums)
            self.tiles[n] = tuple(ts)
        self.total = {n: sum(v) for n, v in self.prod.items()}
        self.port = {}
        for r, ns in m.port_nodes.items():
            for n in ns:
                self.port[n] = r
        self.nbrs = {n: tuple(x for x in NEIGHBORS[n] if x in land) for n in self.nodes}
        self.dist2 = {}
        for n in self.nodes:
            d1 = set(self.nbrs[n])
            d2 = set()
            for x in d1:
                d2.update(self.nbrs[x])
            d2 -= d1
            d2.discard(n)
            self.dist2[n] = tuple(sorted(d2))


_MODELS = {}


def board_model(state):
    m = state.board.map
    bm = _MODELS.get(id(m))
    if bm is None or bm.map is not m:
        if len(_MODELS) > 8:
            _MODELS.clear()
        bm = _MODELS[id(m)] = BoardModel(m)
    return bm


def add(pv, q):
    return (pv[0] + q[0], pv[1] + q[1], pv[2] + q[2], pv[3] + q[3], pv[4] + q[4])


def f_score_vec(pv):
    return sum(pv) + VARIETY * sum(1 for x in pv if x != 0)


def f_pick(bm, avail, pv):
    """F's greedy opening pick for a side whose production is pv: lowest node id on ties."""
    best, bv = None, -1.0
    for n in sorted(avail):
        v = f_score_vec(add(pv, bm.prod[n]))
        if v > bv + 1e-12:
            best, bv = n, v
    return best


def block(bm, avail, n):
    a = set(avail)
    a.discard(n)
    a.difference_update(bm.nbrs[n])
    return a


def prod_of(bm, nodes):
    pv = (0.0, 0.0, 0.0, 0.0, 0.0)
    for n in nodes:
        pv = add(pv, bm.prod[n])
    return pv


def side_features(bm, nodes, avail, other_nodes=()):
    """OPEN_FEATURES for one side holding `nodes` when `avail` nodes are still open."""
    pv = prod_of(bm, nodes)
    total = sum(pv)
    nums = set()
    tile_w = {}
    for n in nodes:
        nums.update(bm.numbers[n])
        for tid, p in bm.tiles[n]:
            tile_w[tid] = tile_w.get(tid, 0.0) + p
    max_tile = max(tile_w.values()) / total if total > 0 else 0.0
    ports = {bm.port[n] for n in nodes if n in bm.port}
    port3 = 1.0 if None in ports else 0.0
    port2 = [r for r in ports if r is not None]
    port2_syn = sum(pv[RI[r]] for r in port2)
    # expansion room: open nodes two steps away, not adjacent to the other side's settlements
    near = set()
    for n in nodes:
        near.update(bm.dist2[n])
    near &= avail
    vals = sorted((bm.total[x] for x in near), reverse=True)
    exp_best = vals[0] if vals else 0.0
    exp_best2 = vals[0] + vals[1] if len(vals) > 1 else exp_best
    return [pv[0], pv[1], pv[2], pv[3], pv[4], total, float(sum(1 for x in pv if x > 0)),
            float(len(nums)), max_tile, port3, port2_syn, 1.0 if port2 else 0.0,
            min(pv[0], pv[1]), min(pv[3], pv[4]), min(pv[2], pv[3], pv[4]),
            exp_best, float(len(vals)), exp_best2]


#: The best measured settings (see RESULTS.md); Opening() with no params uses them.
BEST = {"open_mode": "lookahead", "open_score": "lin", "open_road": "spot",
        "open_weights": "ob_open_weights2.json", "open_top": 16}


class Opening:
    def __init__(self, params=None):
        p = dict(BEST)
        p.update(params or {})
        self.score_kind = p.get("open_score", "lin")     # "f" | "lin"
        self.mode = p.get("open_mode", "lookahead")       # "greedy_f" | "greedy" | "lookahead"
        self.top = int(p.get("open_top", 16))
        self.w = None
        if self.score_kind == "lin":
            wfile = p.get("open_weights", "ob_open_weights2.json")
            path = wfile if os.path.isabs(wfile) else os.path.join(os.path.dirname(
                os.path.abspath(__file__)), wfile)
            with open(path) as fh:
                d = json.load(fh)
            assert d["features"] == OPEN_FEATURES
            self.w = [w / s for w, s in zip(d["coef"], d["sd"])]
            # asymmetric fits (ob_train --asym) weigh the opponent's configuration separately
            self.w_op = ([w / s for w, s in zip(d["coef_op"], d["sd"])] if "coef_op" in d
                         else self.w)
            self.w_first = d.get("first", 0.0)
        # hand-set additions to the "f" score, in production units (one 6/8 tile is 0.139)
        self.port2_w = float(p.get("open_port2", 0.0))
        self.port3_w = float(p.get("open_port3", 0.0))
        self.exp_w = float(p.get("open_exp", 0.0))
        self.deny_w = float(p.get("open_deny", 1.0))     # weight on the opponent's production
        self.road_mode = p.get("open_road", "spot")       # "f": F's road; "spot": see choose_road
        self.road_far = float(p.get("open_road_far", 0.5))  # weight of spots two roads away

    # ---------------------------------------------------------------- configuration score
    def score(self, bm, mine, theirs, avail):
        if self.score_kind == "lin":
            a = side_features(bm, mine, avail)
            b = side_features(bm, theirs, avail)
            return (sum(w * x for w, x in zip(self.w, a))
                    - sum(w * y for w, y in zip(self.w_op, b)))
        pm = prod_of(bm, mine)
        po = prod_of(bm, theirs)
        s = f_score_vec(pm) - self.deny_w * sum(po)
        if self.port2_w or self.port3_w or self.exp_w:
            f = side_features(bm, mine, avail)
            s += self.port2_w * f[10] + self.port3_w * f[9] + self.exp_w * f[15]
        return s

    # ---------------------------------------------------------------- entry point
    def choose(self, state, me, actions, cpu_left=None):
        if not state.is_initial_build_phase:
            return None
        if actions[0].action_type == ActionType.BUILD_ROAD:
            return self.choose_road(state, me, actions) if self.road_mode == "spot" else None
        if actions[0].action_type != ActionType.BUILD_SETTLEMENT:
            return None
        if self.mode == "greedy_f":
            return None
        bm = board_model(state)
        opp = state.colors[1 - state.color_to_index[me]]
        mine = list(state.buildings_by_color[me].get(SETTLEMENT, ()))
        theirs = list(state.buildings_by_color[opp].get(SETTLEMENT, ()))
        avail = set(state.board.board_buildable_ids)
        cand = {a.value: i for i, a in enumerate(actions)}
        first_player = state.colors[0] == me
        best_i, best_v = None, -float("inf")
        for n in self.prefilter(bm, cand, mine, avail):
            v = self.value_of(bm, n, mine, theirs, avail, first_player)
            if v > best_v + 1e-12:
                best_i, best_v = cand[n], v
        return best_i

    # ---------------------------------------------------------------- initial roads
    def predict_rest(self, bm, mine, theirs, avail, first_player):
        """Finish the draft as modelled: our picks by our lookahead, theirs by F's greedy pick."""
        order = ["me", "op", "op", "me"] if first_player else ["op", "me", "me", "op"]
        mine, theirs, avail = list(mine), list(theirs), set(avail)
        for who in order[len(mine) + len(theirs):]:
            if who == "me":
                n = max(self.prefilter(bm, avail, mine, avail),
                        key=lambda x: self.value_of(bm, x, mine, theirs, avail, first_player))
                mine.append(n)
            else:
                n = f_pick(bm, avail, prod_of(bm, theirs))
                theirs.append(n)
            avail = block(bm, avail, n)
        return mine, theirs, avail

    def choose_road(self, state, me, actions):
        """Point the road at the best spot for a third settlement that the rest of the draft, as
        modelled, leaves open: one road beyond the road's far end, else two roads (discounted)."""
        bm = board_model(state)
        opp = state.colors[1 - state.color_to_index[me]]
        mine = list(state.buildings_by_color[me].get(SETTLEMENT, ()))
        theirs = list(state.buildings_by_color[opp].get(SETTLEMENT, ()))
        avail = set(state.board.board_buildable_ids)
        first_player = state.colors[0] == me
        mine_f, theirs_f, avail_f = self.predict_rest(bm, mine, theirs, avail, first_player)
        base = self.score(bm, mine_f, theirs_f, avail_f)
        last = mine[-1]
        gain = {}

        def spot(x):
            if x not in gain:
                gain[x] = self.score(bm, mine_f + [x], theirs_f, block(bm, avail_f, x)) - base
            return gain[x]

        best_i, best_v = None, -float("inf")
        for i, a in enumerate(actions):
            u, v = a.value
            far = v if u == last else u
            near1 = [x for x in bm.nbrs[far] if x in avail_f]
            v1 = max((spot(x) for x in near1), default=-1e9)
            near2 = {y for x in bm.nbrs[far] for y in bm.nbrs[x]
                     if y in avail_f and y != far and y not in near1}
            v2 = max((spot(y) for y in near2), default=-1e9)
            val = max(v1, self.road_far * v2 if v2 > -1e9 else -1e9)
            if val > best_v + 1e-12:
                best_i, best_v = i, val
        return best_i if best_v > -1e8 else None

    def prefilter(self, bm, cand, mine, avail):
        pv = prod_of(bm, mine)
        ranked = sorted(cand, key=lambda n: (-f_score_vec(add(pv, bm.prod[n])), n))
        return ranked[:self.top]

    def value_of(self, bm, n, mine, theirs, avail, first_player):
        """Score of the finished draft after we take n now, both sides playing on as modelled."""
        a = block(bm, avail, n)
        mine2 = mine + [n]
        if self.mode == "greedy":
            return self.score(bm, mine2, theirs, a)
        if len(mine2) == 2:
            if len(theirs) == 2:                 # P1's last pick: nothing follows
                return self.score(bm, mine2, theirs, a)
            # P2's second pick: P1 answers with its own second settlement
            o = f_pick(bm, a, prod_of(bm, theirs))
            return self.score(bm, mine2, theirs + [o], block(bm, a, o))
        # our first settlement
        if first_player:
            # P1: the opponent takes two in a row, then we take our best second
            po = prod_of(bm, theirs)
            o1 = f_pick(bm, a, po)
            a1 = block(bm, a, o1)
            o2 = f_pick(bm, a1, add(po, bm.prod[o1]))
            a2 = block(bm, a1, o2)
            th = theirs + [o1, o2]
            best = -float("inf")
            for m2 in self.prefilter(bm, a2, mine2, a2):
                best = max(best, self.score(bm, mine2 + [m2], th, block(bm, a2, m2)))
            return best
        # P2: we take our second right after; then P1 answers
        best = -float("inf")
        po = prod_of(bm, theirs)
        for m2 in self.prefilter(bm, a, mine2, a):
            a1 = block(bm, a, m2)
            o = f_pick(bm, a1, po)
            best = max(best, self.score(bm, mine2 + [m2], theirs + [o], block(bm, a1, o)))
        return best
