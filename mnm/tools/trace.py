"""Replay one arena game with a trace of every decision our agent makes.

    python -m mnm.tools.trace --board 990003 --game 7 [--a-params JSON] [--b examples/f_agent.py]

Plays the game exactly as the arena would (same board, seats and dice for that board seed and game
index), and prints, for each of A's decisions, the top candidate actions with their values, plus a
line for every action B takes. Use it on lost games (board_seed and game in the arena logs).
"""
from catan_kit._patch import ensure_hash_seed

if __name__ == "__main__":
    ensure_hash_seed()

import argparse
import json
import sys

from catan_kit.match import DEFAULT_KEY
from mnm.tools.arena import ArenaSeat, COLORS, make_agent, play_one


def short(a):
    v = a.value
    if a.action_type.name == "MARITIME_TRADE":
        give = [x for x in v[:4] if x]
        v = f"{len(give)}x{give[0]}->{v[4]}"
    return f"{a.action_type.name}{'' if v is None else ' ' + str(v)}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="mnm/agent/agent.py")
    ap.add_argument("--a-params", default=None)
    ap.add_argument("--b", default="examples/f_agent.py")
    ap.add_argument("--board", type=int, required=True)
    ap.add_argument("--game", type=int, required=True)
    ap.add_argument("--top", type=int, default=3)
    args = ap.parse_args(argv)
    agent = make_agent(args.a, "trace_a", json.loads(args.a_params) if args.a_params else None)
    agent.vps_to_win, agent.deadline_tight = 10, False   # normally set by _decide
    opp = make_agent(args.b, "trace_b", None)

    orig_av = agent.action_value

    def traced_decide(obs, actions):
        st = obs._game.state
        vals = []
        for a in actions:
            try:
                vals.append((orig_av(st, obs.me, a), a))
            except Exception as e:  # pragma: no cover - diagnostic only
                vals.append((float("nan"), a))
        i = Agent_decide(obs, actions)
        ps = st.player_state
        k = f"P{st.color_to_index[obs.me]}_"
        o = f"P{1 - st.color_to_index[obs.me]}_"
        hand = "".join(f"{r[0]}{ps[k + r + '_IN_HAND']}" for r in ("WOOD", "BRICK", "SHEEP", "WHEAT", "ORE"))
        print(f"t{st.num_turns:3d} A vp {ps[k + 'ACTUAL_VICTORY_POINTS']}-{ps[o + 'VICTORY_POINTS']} "
              f"hand {hand} -> {short(actions[i])}")
        if len(actions) > 1:
            for v, a in sorted(vals, key=lambda x: -x[0] if x[0] == x[0] else 1)[:args.top]:
                print(f"        {v:.4f}  {short(a)}")
        return i

    Agent_decide = agent.decide
    agent.decide = traced_decide

    class OppLogger:
        def __init__(self, inner):
            self.inner = inner

        def decide(self, obs, actions):
            i = self.inner.decide(obs, actions)
            print(f"t{obs.turn:3d}     B -> {short(actions[i])}")
            return i

    seat_a = ArenaSeat(COLORS[0], agent, clocked=True)
    seat_b = ArenaSeat(COLORS[1], OppLogger(opp), clocked=True)
    rec = play_one(seat_a, seat_b, args.board, args.game, DEFAULT_KEY)
    print(json.dumps({k: rec[k] for k in ("winner", "turns", "a_first")}))
    print("A:", json.dumps({k: rec["a"][k] for k in ("vp", "settlements", "cities", "has_road",
                                                     "has_army", "vp_cards", "knights")}))
    print("B:", json.dumps({k: rec["b"][k] for k in ("vp", "settlements", "cities", "has_road",
                                                     "has_army", "vp_cards", "knights")}))


if __name__ == "__main__":
    sys.exit(main())
