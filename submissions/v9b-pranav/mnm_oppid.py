"""Is the opponent F? Checked from its opening settlements, across the games of one process.

F's opening is fully predictable: each initial settlement maximises its value function, whose
leading term there is production plus F's variety bonus (4 x 2.778% per resource type produced),
F's other terms being 1e4 times smaller. So after each opening we replay the snake draft from the
game's action records, and at each of the opponent's placements check whether its node was one of
the best by that score given the settlements on the board at the time. F matches every time;
another bot rarely matches every one of eight placements over four games.

The rules allow adapting to the opponent (PROBLEM_STATEMENT section 4: one Agent object sees many
games against the same opponent, and may learn from them).
"""
from catanatron.models.board import STATIC_GRAPH
from catanatron.models.enums import ActionType
from catanatron.models.map import number_probability

VARIETY = 4 * 2.778 / 100
RESOURCES = ("WOOD", "BRICK", "SHEEP", "WHEAT", "ORE")
NEIGHBORS = {x: tuple(STATIC_GRAPH.neighbors(x)) for x in STATIC_GRAPH.nodes}


def _node_prod(catan_map, n):
    p = dict.fromkeys(RESOURCES, 0.0)
    for t in catan_map.adjacent_tiles[n]:
        if t.resource is not None:
            p[t.resource] += number_probability(t.number)
    return p


def _f_score(prods):
    """F's leading opening term for a set of settlements: production + variety (the robber starts on
    the desert, which produces nothing)."""
    tot = dict.fromkeys(RESOURCES, 0.0)
    for p in prods:
        for r, v in p.items():
            tot[r] += v
    return sum(tot.values()) + VARIETY * sum(1 for v in tot.values() if v != 0)


def f_like_placements(state, opp):
    """(checks, matches) for the opponent's opening settlements in this game, or None if the
    opening is not finished."""
    settles = [(r.action.color, r.action.value) for r in state.action_records
               if r.action.action_type == ActionType.BUILD_SETTLEMENT][:4]
    if len(settles) < 4:
        return None
    m = state.board.map
    blocked, own = set(), {c: [] for c in state.colors}
    checks = matches = 0
    for color, node in settles:
        if color == opp:
            base = [_node_prod(m, x) for x in own[color]]
            best = max(_f_score(base + [_node_prod(m, n)]) for n in m.land_nodes if n not in blocked)
            checks += 1
            # Scores differ by multiples of 1/36 (a pip) and of 0.11112 (a resource type), so two
            # nodes are either within ~4e-5 of each other (four pips traded for one type: F's other
            # terms, reach and buildable nodes, then decide) or at least 0.027 apart.
            matches += _f_score(base + [_node_prod(m, node)]) >= best - 1e-4
        blocked.add(node)
        blocked.update(NEIGHBORS[node])
        own[color].append(node)
    return checks, matches


class OpponentID:
    # F matched 16/16 placements over 8 games; the rule bot 14/16, obot 8/16, v2 3/8.
    def __init__(self, min_checks=6, threshold=0.97):
        self.min_checks, self.threshold = min_checks, threshold
        self.checks = self.matches = 0
        self.scored = set()

    def is_f(self):
        return self.checks >= self.min_checks and self.matches >= self.threshold * self.checks

    def observe(self, state, me):
        """Call at every decision. Scores each game's opening once, as soon as it is complete."""
        if state.is_initial_build_phase and len(state.action_records) < 8:
            return
        recs = state.action_records
        sig = tuple((r.action.color, r.action.value) for r in recs[:8])
        if sig in self.scored:
            return
        opp = state.colors[1 - state.color_to_index[me]]
        res = f_like_placements(state, opp)
        if res is None:
            return
        self.scored.add(sig)
        self.checks += res[0]
        self.matches += res[1]
