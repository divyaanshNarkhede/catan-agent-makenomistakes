"""Paired comparison of two arena logs played on the same games (same --seed0, --games, --key).

    python mnm/bots/sbot/sb_paired.py mnm/runs/sbot_d1.jsonl mnm/runs/sbot_d3.jsonl [...]

Each game index is the same board, seat and dice in both runs, so the per-game difference
d = win(y) - win(x) has far less variance than two independent win rates.
"""
import json
import sys


def load(path):
    with open(path) as fh:
        return {r["game"]: r["winner"] == "a" for r in map(json.loads, fh) if r}


def main(paths):
    base = load(paths[0])
    print(f"base {paths[0]}: {sum(base.values()) / len(base):.4f} over {len(base)}")
    for p in paths[1:]:
        other = load(p)
        common = sorted(set(base) & set(other))
        d = [other[g] - base[g] for g in common]
        n = len(d)
        m = sum(d) / n
        var = sum((x - m) ** 2 for x in d) / max(n - 1, 1)
        ci = 1.96 * (var / n) ** 0.5
        flips_up = sum(1 for x in d if x > 0)
        flips_down = sum(1 for x in d if x < 0)
        print(f"{p}: {sum(other[g] for g in common) / n:.4f}   paired diff {m:+.4f} +-{ci:.4f}  "
              f"({flips_up} games won that base lost, {flips_down} lost that base won, n={n})")


if __name__ == "__main__":
    main(sys.argv[1:])
