"""Hyde@IITB Catan agent: Balanced placement + expand-then-city + Longest Road chasing.

Rule-based bot from our offline strategy study (see report). One sampled world per decision,
used only to read public state and, for road choices, to simulate the road we build.
"""
import os
import sys
import random

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from strategies import B_LongestRoad  # noqa: E402

BOT_CLASS = B_LongestRoad


class Agent:
    def __init__(self):
        self.rng = random.Random(0)
        self.bot = None

    def decide(self, obs, playable_actions) -> int:
        try:
            if self.bot is None or self.bot.color != obs.me:
                self.bot = BOT_CLASS(obs.me)
            world = obs.sample_world(self.rng)
            action = self.bot.decide(world, playable_actions)
            return playable_actions.index(action)
        except Exception:
            return 0
