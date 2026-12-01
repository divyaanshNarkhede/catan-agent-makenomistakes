"""mnm.tools.arena with seat B off the clock: B may think as long as it likes, A keeps the harness's
clock. For opponents whose strength depends on time (catanatron's tree search and Monte Carlo
players lose to F only because they run out of clock), so that they play at full strength.

    python -m mnm.tools.arena_free --a <our agent> --b mnm/bots/zoo-divyaansh/agent.py \
        --b-params '{"kind": "alphabeta", "depth": 2}' --games 200
"""
from catan_kit._patch import ensure_hash_seed

if __name__ == "__main__":
    ensure_hash_seed()

import sys

import mnm.tools.arena as A


def run_chunk(job):
    path_a, path_b, params_a, params_b, pairs, key, clocked = job
    seat_a = A.ArenaSeat(A.COLORS[0], A.make_agent(path_a, "arena_agent_a", params_a), clocked=clocked)
    seat_b = A.ArenaSeat(A.COLORS[1], A.make_agent(path_b, "arena_agent_b", params_b), clocked=False)
    return [A.play_one(seat_a, seat_b, board_seed, gi, key) for board_seed, gi in pairs]


A.run_chunk = run_chunk

if __name__ == "__main__":
    sys.exit(A.main())
