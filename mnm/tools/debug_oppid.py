"""Where does the F-pick replica disagree with F? Replays one game's opening and prints, for each of
F's placements, F's node and the replica's best nodes with their scores and F's full value.

    python -m mnm.tools.debug_oppid --board 300001 --game 2
"""
from catan_kit._patch import ensure_hash_seed

if __name__ == "__main__":
    ensure_hash_seed()

import argparse
import os
import sys

from catan_kit.match import DEFAULT_KEY
from mnm.tools.arena import ArenaSeat, COLORS, make_agent, play_one

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "agent"))
import mnm_oppid as O  # noqa: E402
import mnm_core as C  # noqa: E402
from catanatron.models.enums import Action, ActionType  # noqa: E402


class Spy:
    """Wraps F; on each initial settlement decision prints F's choice against the replica."""

    def __init__(self, inner):
        self.inner = inner

    def decide(self, obs, actions):
        i = self.inner.decide(obs, actions)
        st = obs._game.state
        if st.is_initial_build_phase and actions[0].action_type == ActionType.BUILD_SETTLEMENT:
            m = st.board.map
            own = [O._node_prod(m, n) for n in st.buildings_by_color[obs.me].get("SETTLEMENT", [])]
            rows = []
            for a in actions:
                s = O._f_score(own + [O._node_prod(m, a.value)])
                fv = C.f_value(C.after(st, a), obs.me)
                rows.append((s, fv, a.value))
            rows.sort(reverse=True)
            print(f"F placed {actions[i].value}; replica top 4 (score, F value, node):")
            for r in rows[:4]:
                print(f"   {r[0]:.6f}  {r[1]:.6e}  {r[2]}")
            best_fv = max(rows, key=lambda r: r[1])
            print(f"   F-value argmax: node {best_fv[2]}")
        return i


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--board", type=int, default=300001)
    ap.add_argument("--game", type=int, default=2)
    args = ap.parse_args(argv)
    me = make_agent("mnm/agent/agent.py", "dbg_a", None)
    f = make_agent("examples/f_agent.py", "dbg_b", None)
    play_one(ArenaSeat(COLORS[0], me), ArenaSeat(COLORS[1], Spy(f)), args.board, args.game, DEFAULT_KEY)


if __name__ == "__main__":
    sys.exit(main())
