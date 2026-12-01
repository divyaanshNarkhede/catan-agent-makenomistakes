"""Checks for obot's opening model: does f_pick predict F's real opening picks, and how long does
choose() take?

    python mnm/bots/obot/ob_check.py
"""
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import catan_kit  # noqa: F401,E402
from catanatron.game import Game  # noqa: E402
from catanatron.models.enums import ActionType, SETTLEMENT  # noqa: E402
from catanatron.models.player import Color  # noqa: E402
from catanatron.players.value import ValueFunctionPlayer  # noqa: E402

import ob_core as C  # noqa: E402
import ob_opening as O  # noqa: E402


def main():
    agree = total = 0
    times = []
    op = O.Opening({"open_mode": "lookahead", "open_score": "f"})
    for seed in range(200):
        random.seed(seed)
        g = Game([ValueFunctionPlayer(Color.RED), ValueFunctionPlayer(Color.BLUE)], seed=seed)
        while g.state.is_initial_build_phase:
            acts = g.playable_actions
            st = g.state
            color = st.current_color()
            if acts[0].action_type == ActionType.BUILD_SETTLEMENT:
                bm = O.board_model(st)
                pv = O.prod_of(bm, st.buildings_by_color[color].get(SETTLEMENT, ()))
                pred = O.f_pick(bm, set(st.board.board_buildable_ids), pv)
                best = max(acts, key=lambda a: C.f_value(C.after(st, a), color))
                total += 1
                agree += pred == best.value
                t0 = time.process_time()
                op.choose(st, color, acts)
                times.append(time.process_time() - t0)
            g.play_tick()
    print(f"f_pick agrees with F's real pick in {agree}/{total} opening settlements")
    times.sort()
    print(f"choose(): mean {1000 * sum(times) / len(times):.2f} ms, median "
          f"{1000 * times[len(times) // 2]:.2f} ms, max {1000 * times[-1]:.2f} ms")


if __name__ == "__main__":
    main()
