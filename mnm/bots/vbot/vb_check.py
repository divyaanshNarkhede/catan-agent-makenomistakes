"""vb_core.features must start with exactly mnm_core.features; also times both."""
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "mnm", "agent"))

import catan_kit  # noqa: E402,F401
from catanatron.game import Game  # noqa: E402
from catanatron.models.player import Color  # noqa: E402
from catanatron.players.value import ValueFunctionPlayer  # noqa: E402
import mnm_core as M  # noqa: E402
import vb_core as V  # noqa: E402

n = bad = 0
tm = tv = 0.0
for seed in range(4):
    random.seed(seed)
    game = Game([ValueFunctionPlayer(Color.RED), ValueFunctionPlayer(Color.BLUE)], seed=seed)
    while game.winning_color() is None and game.state.num_turns < 300:
        for c in game.state.colors:
            t0 = time.perf_counter()
            a = M.features(game.state, c)
            t1 = time.perf_counter()
            b = V.features(game.state, c)
            t2 = time.perf_counter()
            tm += t1 - t0
            tv += t2 - t1
            n += 1
            assert len(b) == len(V.FEATURES) == len(M.FEATURES) + len(V.EXTRA_FEATURES)
            if a != b[:len(a)]:
                bad += 1
        game.play_tick()
print(f"{n} positions, {bad} prefix mismatches; mnm_core {tm / n * 1e6:.0f} us, vb_core {tv / n * 1e6:.0f} us")
print("last extras:", dict(zip(V.EXTRA_FEATURES, [round(x, 3) for x in b[len(a):]])))
