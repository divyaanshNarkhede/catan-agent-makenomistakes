"""Check mnm_core against the engine: same values as F's base_fn, and how much faster.

    python -m mnm.tools.check_core
"""
from catan_kit._patch import ensure_hash_seed

if __name__ == "__main__":
    ensure_hash_seed()

import os
import random
import sys
import time

import catan_kit  # noqa: F401
from catanatron.game import Game
from catanatron.models.enums import ActionType
from catanatron.models.player import Color
from catanatron.players.value import DEFAULT_WEIGHTS, ValueFunctionPlayer, get_value_fn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "agent"))
import mnm_core as C  # noqa: E402

BASE = get_value_fn("base_fn", DEFAULT_WEIGHTS)
DETERMINISTIC = {ActionType.END_TURN, ActionType.BUILD_SETTLEMENT, ActionType.BUILD_ROAD,
                 ActionType.BUILD_CITY, ActionType.MARITIME_TRADE, ActionType.PLAY_KNIGHT_CARD,
                 ActionType.PLAY_YEAR_OF_PLENTY, ActionType.PLAY_MONOPOLY,
                 ActionType.PLAY_ROAD_BUILDING, ActionType.DISCARD_RESOURCE}


def main():
    checked = mismatched = 0
    worst = 0.0
    t_copy_engine = t_copy_fast = t_val_engine = t_val_fast = t_feat = 0.0
    n_time = 0
    for seed in range(5):
        random.seed(seed)
        game = Game([ValueFunctionPlayer(Color.RED), ValueFunctionPlayer(Color.BLUE)], seed=seed)
        while game.winning_color() is None and game.state.num_turns < 400:
            actions = game.playable_actions
            if len(actions) > 1:
                color = game.state.current_color()
                for a in actions:
                    if a.action_type not in DETERMINISTIC:
                        continue
                    g = game.copy()
                    g.execute(a)
                    v_engine = BASE(g, color)
                    s = C.after(game.state, a)
                    v_fast = C.f_value(s, color)
                    assert len(C.features(s, color)) == C.NF
                    checked += 1
                    rel = abs(v_engine - v_fast) / max(1.0, abs(v_engine))
                    worst = max(worst, rel)
                    if rel > 1e-9:
                        mismatched += 1
                        if mismatched <= 3:
                            print("MISMATCH", a, v_engine, v_fast)
                # timing on this position
                t0 = time.perf_counter(); g = game.copy(); t1 = time.perf_counter()
                s = C.copy_state(game.state); t2 = time.perf_counter()
                BASE(game, color); t3 = time.perf_counter()
                C.f_value(game.state, color); t4 = time.perf_counter()
                C.features(game.state, color); t5 = time.perf_counter()
                t_copy_engine += t1 - t0; t_copy_fast += t2 - t1
                t_val_engine += t3 - t2; t_val_fast += t4 - t3; t_feat += t5 - t4
                n_time += 1
            game.play_tick()
    print(f"checked {checked} successor values, {mismatched} mismatches, worst rel diff {worst:.2e}")
    us = 1e6 / n_time
    print(f"per call over {n_time} positions: Game.copy {t_copy_engine * us:.0f} us, copy_state "
          f"{t_copy_fast * us:.0f} us, base_fn {t_val_engine * us:.0f} us, f_value {t_val_fast * us:.0f} us, "
          f"features {t_feat * us:.0f} us")


if __name__ == "__main__":
    main()
