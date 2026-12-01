"""Catanatron's own players behind the hackathon Agent interface, for the overfitting check.

    Agent({"kind": "alphabeta", "depth": 2})   # kinds below; F variants take "scale": {weight: factor}

Each decision hands the player the harness's masked copy of the game (obs._game) and returns the
index of the action it picks. These bots are built differently from ours (tree search, Monte Carlo,
random and rule players, F with other weights), which is the point: our league was mostly our own
1-ply learned-value agents and F's relatives.
"""
import random

from catanatron.models.player import Color, RandomPlayer
from catanatron.players.mcts import MCTSPlayer
from catanatron.players.minimax import AlphaBetaPlayer, SameTurnAlphaBetaPlayer
from catanatron.players.playouts import GreedyPlayoutsPlayer
from catanatron.players.search import VictoryPointPlayer
from catanatron.players.value import (CONTENDER_WEIGHTS, DEFAULT_WEIGHTS, ValueFunctionPlayer,
                                      base_fn)
from catanatron.players.weighted_random import WeightedRandomPlayer


class ScaledF(ValueFunctionPlayer):
    """F with other weights. catanatron's get_value_fn ignores the weights it is given for base_fn
    (it always builds DEFAULT_WEIGHTS), so build the value function here."""

    def __init__(self, color, weights, epsilon=None):
        super().__init__(color, None, weights, epsilon=epsilon)
        self.fn = base_fn(weights)

    def decide(self, game, playable_actions):
        if len(playable_actions) == 1:
            return playable_actions[0]
        if self.epsilon is not None and random.random() < self.epsilon:
            return random.choice(playable_actions)
        best_value, best_action = float("-inf"), playable_actions[0]
        for action in playable_actions:
            g = game.copy()
            g.execute(action)
            v = self.fn(g, self.color)
            if v > best_value:
                best_value, best_action = v, action
        return best_action


def build(p):
    kind = p.get("kind", "random")
    c = Color.RED
    if kind == "random":
        return RandomPlayer(c)
    if kind == "weighted_random":
        return WeightedRandomPlayer(c)
    if kind == "vp":
        return VictoryPointPlayer(c)
    if kind == "value":                       # F, optionally with scaled weights or noise
        base = CONTENDER_WEIGHTS if p.get("contender") else DEFAULT_WEIGHTS
        w = {k: v * p.get("scale", {}).get(k, 1.0) for k, v in base.items()}
        if p.get("scale") and not p.get("contender"):
            return ScaledF(c, w, epsilon=p.get("epsilon"))
        return ValueFunctionPlayer(c, "C" if p.get("contender") else None, w, epsilon=p.get("epsilon"))
    if kind == "alphabeta":
        return AlphaBetaPlayer(c, depth=p.get("depth", 2), prunning=p.get("prunning", False))
    if kind == "sameturn_alphabeta":
        return SameTurnAlphaBetaPlayer(c, depth=p.get("depth", 2))
    if kind == "mcts":
        return MCTSPlayer(c, num_simulations=p.get("sims", 10))
    if kind == "playouts":
        return GreedyPlayoutsPlayer(c, num_playouts=p.get("playouts", 10))
    raise ValueError(kind)


class Agent:
    def __init__(self, params=None):
        self.player = build(params or {})

    def decide(self, obs, playable_actions):
        self.player.color = obs.me
        a = self.player.decide(obs._game, playable_actions)
        return playable_actions.index(a)
