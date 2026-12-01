"""Does the opponent detector tell F from other bots? Plays a few games against each and prints what
the agent concluded.

    python -m mnm.tools.check_oppid --games 8
"""
from catan_kit._patch import ensure_hash_seed

if __name__ == "__main__":
    ensure_hash_seed()

import argparse
import json
import sys

from catan_kit.match import DEFAULT_KEY
from mnm.tools.arena import ArenaSeat, COLORS, make_agent, play_one

OPPONENTS = [
    ("F", "examples/f_agent.py", None),
    ("fastF", "mnm/bots/fastf/agent.py", None),
    ("v2", "mnm/agent/agent.py", None),
    ("hbot", "mnm/bots/hbot/agent.py", {"vpcard_w": 120, "win_w": 1e16, "lr_w": 1e5}),
    ("obot", "mnm/bots/obot/agent.py", {"open_mode": "lookahead", "open_score": "lin"}),
    ("rulebot", "submissions/v0-rulebot/agent.py", None),
]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=8)
    args = ap.parse_args(argv)
    for name, path, params in OPPONENTS:
        me = make_agent("mnm/agent/agent.py", f"oid_a_{name}", {"vs_f": {"w": {"disc_me": -0.15}}})
        opp = make_agent(path, f"oid_b_{name}", params)
        seat_a, seat_b = ArenaSeat(COLORS[0], me), ArenaSeat(COLORS[1], opp)
        trail = []
        for i in range(args.games):
            play_one(seat_a, seat_b, 300000 + i // 2, i, DEFAULT_KEY)
            trail.append(f"{me.oppid.matches}/{me.oppid.checks}")
        print(f"{name:7s} matches/checks after each game: {' '.join(trail)}  -> is F: {me.oppid.is_f()}")


if __name__ == "__main__":
    sys.exit(main())
