"""Summarise arena logs: win rate, and where the points (and the losses) come from.

    python -m mnm.tools.summarize mnm/runs/v1_vs_f.jsonl [more.jsonl ...]
"""
import json
import sys
from collections import Counter, defaultdict

RES = ["WOOD", "BRICK", "SHEEP", "WHEAT", "ORE"]


def ci95(p, n):
    return 1.96 * (p * (1 - p) / max(n, 1)) ** 0.5


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def vp_sources(side):
    return dict(settle=side["settlements"], city=2 * side["cities"], road=2 * side["has_road"],
                army=2 * side["has_army"], vpcard=side["vp_cards"])


def summarize(records, out=print):
    n = len(records)
    if n == 0:
        out("no records")
        return
    wins = [r for r in records if r["winner"] == "a"]
    losses = [r for r in records if r["winner"] == "b"]
    draws = [r for r in records if r["winner"] is None]
    p = len(wins) / n
    out(f"games {n}   A win rate {p:.4f} +-{ci95(p, n):.4f}   ({len(wins)} W / {len(losses)} L / "
        f"{len(draws)} no winner)")
    for first in (True, False):
        sub = [r for r in records if r["a_first"] == first]
        if sub:
            q = sum(r["winner"] == "a" for r in sub) / len(sub)
            out(f"  A sitting {'first ' if first else 'second'}: {q:.3f} over {len(sub)}")
    out(f"turns: mean {mean(r['turns'] for r in records):.1f}   in A wins "
        f"{mean(r['turns'] for r in wins):.1f}   in A losses {mean(r['turns'] for r in losses):.1f}")

    # Turn-length buckets: does A lose the long games or the short ones?
    buckets = defaultdict(lambda: [0, 0])
    for r in records:
        b = min(r["turns"] // 20 * 20, 140)
        buckets[b][0] += r["winner"] == "a"
        buckets[b][1] += 1
    out("  win rate by game length: " + "  ".join(
        f"{b}-{b + 19}:{w / t:.2f}({t})" for b, (w, t) in sorted(buckets.items())))

    out("\nhow points were made (mean at game end)")
    out(f"  {'':22s} {'VP':>5s} {'settle':>6s} {'city':>5s} {'road':>5s} {'army':>5s} {'vpcard':>6s}")
    for label, recs, side in (("A when A wins", wins, "a"), ("B when A wins", wins, "b"),
                              ("A when A loses", losses, "a"), ("B when A loses", losses, "b")):
        if not recs:
            continue
        src = [vp_sources(r[side]) for r in recs]
        out(f"  {label:22s} {mean(r[side]['vp'] for r in recs):5.2f} "
            + " ".join(f"{mean(s[k] for s in src):{w}.2f}"
                       for k, w in (("settle", 6), ("city", 5), ("road", 5), ("army", 5),
                                    ("vpcard", 6))))
    for side in ("a", "b"):
        out(f"  {side.upper()}: longest road in {mean(r[side]['has_road'] for r in records):.2f} of "
            f"games, largest army in {mean(r[side]['has_army'] for r in records):.2f}, "
            f"knights {mean(r[side]['knights'] for r in records):.2f}, "
            f"road length {mean(r[side]['road_len'] for r in records):.1f}")

    out("\nactions per game (mean)")
    keys = ["BUILD_SETTLEMENT", "BUILD_CITY", "BUILD_ROAD", "BUY_DEVELOPMENT_CARD",
            "PLAY_KNIGHT_CARD", "MARITIME_TRADE", "PLAY_MONOPOLY", "PLAY_YEAR_OF_PLENTY",
            "PLAY_ROAD_BUILDING", "DISCARD_RESOURCE", "robbed"]
    short = ["settle", "city", "road", "devbuy", "knight", "trade", "mono", "yop", "rb", "discard",
             "robbed"]
    out("  " + " " * 4 + " ".join(f"{s:>7s}" for s in short))
    for side in ("a", "b"):
        out(f"  {side.upper()}:  " + " ".join(
            f"{mean(r[side]['actions'].get(k, 0) for r in records):7.2f}" for k in keys))
    out(f"  sevens rolled: A {mean(r['sevens'].get('a', 0) for r in records):.2f}  "
        f"B {mean(r['sevens'].get('b', 0) for r in records):.2f}")

    op = [r for r in records if r.get("opening")]
    if op:
        out("\nopening (effective production after placement, per roll)")
        for side in ("a", "b"):
            tot = [sum(r["opening"][side]["production"].values()) for r in op]
            per = {res: mean(r["opening"][side]["production"][res] for r in op) for res in RES}
            out(f"  {side.upper()}: total {mean(tot):.3f}   " +
                " ".join(f"{res[:2]}:{v:.3f}" for res, v in per.items()) +
                f"   resource types {mean(sum(v > 0 for v in r['opening'][side]['production'].values()) for r in op):.2f}")
        diffs = defaultdict(lambda: [0, 0])
        for r in op:
            d = (sum(r["opening"]["a"]["production"].values())
                 - sum(r["opening"]["b"]["production"].values()))
            b = max(-3, min(3, round(d / 0.05)))
            diffs[b][0] += r["winner"] == "a"
            diffs[b][1] += 1
        out("  A win rate by opening production edge (units of 0.05):  " + "  ".join(
            f"{b:+d}:{w / t:.2f}({t})" for b, (w, t) in sorted(diffs.items())))

    # Leads: VP difference at fixed turns, and how often a lead at turn T turned into a loss.
    out("\nVP lead (A - B) by turn, as seen at A's or B's end of turn")
    for T in (20, 40, 60, 80):
        at = [(r, r["vp_track"][T - 1]) for r in records if len(r["vp_track"]) >= T]
        if not at:
            continue
        ahead = [r for r, (a, b) in at if a > b]
        behind = [r for r, (a, b) in at if a < b]
        out(f"  turn {T:3d}: games {len(at):4d}  mean lead {mean(a - b for _, (a, b) in at):+.2f}  "
            f"A ahead in {len(ahead) / len(at):.2f} -> wins {mean(r['winner'] == 'a' for r in ahead):.2f};"
            f"  A behind in {len(behind) / len(at):.2f} -> wins {mean(r['winner'] == 'a' for r in behind):.2f}")

    out("\nA's clock")
    cpu = [r["a"]["cpu_s"] for r in records]
    out(f"  CPU per game mean {mean(cpu) * 1000:.0f} ms, worst {max(cpu) * 1000:.0f} ms;  "
        f"decisions/game {mean(r['a']['decisions'] for r in records):.1f};  "
        f"games over clock {sum(r['a']['over'] is not None for r in records)};  "
        f"errors {sum(r['a']['errors'] for r in records)};  "
        f"worst decision {max(r['a']['max_decision_ms'] for r in records):.1f} ms")
    agg = defaultdict(lambda: [0, 0.0, 0.0])
    for r in records:
        for k, (c, tot, mx) in r["a"]["by_prompt"].items():
            agg[k][0] += c
            agg[k][1] += tot
            agg[k][2] = max(agg[k][2], mx)
    out("  per decision type: " + "  ".join(
        f"{k} {c / n:.1f}/g {tot / max(c, 1):.2f}ms (max {mx:.0f})"
        for k, (c, tot, mx) in sorted(agg.items(), key=lambda kv: -kv[1][1])))
    errs = [r["a"]["first_error"] for r in records if r["a"].get("first_error")]
    if errs:
        out("  first error seen:\n" + errs[0])
    bcpu = [r["b"]["cpu_s"] for r in records]
    out(f"B's clock: mean {mean(bcpu) * 1000:.0f} ms/game, over clock "
        f"{sum(r['b']['over'] is not None for r in records)}, errors {sum(r['b']['errors'] for r in records)}")


def main(paths):
    records = []
    for path in paths:
        with open(path) as fh:
            records.extend(json.loads(line) for line in fh if line.strip())
    summarize(records)


if __name__ == "__main__":
    main(sys.argv[1:])
