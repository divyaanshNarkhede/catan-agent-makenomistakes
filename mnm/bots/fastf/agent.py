"""F on fast primitives, for testing only: catan_kit.evaluate against examples/f_agent.py stays the
reference.

Same algorithm as examples/f_agent.py: for every legal action, apply it to a copy of the world and
score the result with catanatron's base_fn (here mnm_core.f_value, checked equal to it on 3,595
positions); first maximum wins. Random results (a steal, a roll, the card drawn) are drawn by the
engine exactly as in F's own copies, so the choices are the same in distribution. F's value never
reads the opponent's hidden cards, so using the harness's masked view instead of a fresh
sample_world changes nothing. About a quarter of F's CPU.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "agent"))
import mnm_core as C  # noqa: E402
from catanatron.apply_action import apply_action  # noqa: E402


class Agent:
    def __init__(self, params=None):
        pass

    def decide(self, obs, playable_actions):
        state, me = obs._game.state, obs.me
        best_i, best_v = 0, None
        for i, a in enumerate(playable_actions):
            s = C.copy_state(state)
            try:
                apply_action(s, a)
            except Exception:
                continue
            v = C.f_value(s, me)
            if best_v is None or v > best_v:
                best_i, best_v = i, v
        return best_i
