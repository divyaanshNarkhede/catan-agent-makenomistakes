"""Paired comparison of two arena logs played on the same games (same --seed0, --games, opponent).

    python mnm/bots/mbot/mb_paired.py mnm/runs/mbot_ctrl.jsonl mnm/runs/mbot_look1.jsonl

Counts the games each version won that the other lost, and gives the difference in win rate with a
95% interval from the discordant games alone (the concordant ones cancel).
"""
import json
import sys


def load(path):
    with open(path) as fh:
        return {r["game"]: r["winner"] == "a" for r in map(json.loads, fh) if r}


def main(a, b):
    ra, rb = load(a), load(b)
    common = sorted(set(ra) & set(rb))
    only_a = sum(ra[g] and not rb[g] for g in common)
    only_b = sum(rb[g] and not ra[g] for g in common)
    n = len(common)
    d = (only_b - only_a) / n
    se = ((only_a + only_b) - (only_b - only_a) ** 2 / n) ** 0.5 / n
    print(f"{n} common games: A {sum(ra[g] for g in common) / n:.4f}  B {sum(rb[g] for g in common) / n:.4f}"
          f"   B-A {d:+.4f} +-{1.96 * se:.4f}   (B only {only_b}, A only {only_a})")


if __name__ == "__main__":
    main(*sys.argv[1:3])
