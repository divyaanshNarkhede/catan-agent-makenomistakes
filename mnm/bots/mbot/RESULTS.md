# mbot: v2 plus a lookahead through the opponent's turn, with the opponent played as F

Method. Where v2's 1-ply search is unsure (the best candidates within `look_gap` of each other in
P(win)), each of the top `look_k` candidates is followed to the start of our next turn: the candidate
is applied, our turn is finished greedily by the 1-ply search (up to 4 actions) and ended; the
opponent's roll is enumerated over the 11 dice sums, merging sums with identical payouts; on a 7 both
sides discard (we by our value, the opponent by F's) and F moves the robber; then the opponent plays
its turn exactly as F does (argmax of f_value over its successors, F's own random steals and draws),
up to 8 decisions. The leaf, the start of our next turn, is scored by the learned value from our
seat, so every plan is compared in the same currency (sbot's own-turn search lost points by
comparing mid-turn leaves). Everything else is v2 (`mnm_value_lv2a.json` + `{"disc_me": -0.15}` +
obot's opening).

Two noise fixes made the difference between nothing and a gain:
* dev-card leaf averaging: a candidate that buys a card is followed with one card, and the leaf is
  averaged over the unseen pile by swapping the card in place (exact, since F's play never depends on
  our hidden cards). Without it, one sampled VP card (+0.6 logit) decided the comparison.
* common random numbers: every candidate's simulation in a decision starts from the same random
  seed, so the random steals and draws are paired across candidates.

Clock: the lookahead runs only with more than `look_min_cpu` = 0.35 s left, spends at most
`look_max_s` = 0.15 s per decision, keeps `look_reserve_s` = 0.25 s untouched, and does not start a
candidate that would likely overrun (1.5x the previous candidate's cost).

All runs: arena, 400 games, 2 workers, team machine (EPYC 9R14, shared). "fastF" =
`mnm/bots/fastf/agent.py` (F's exact algorithm on fast primitives). Paired = same boards, dice and
seats; the interval on a paired difference uses the discordant games only.

| # | variant | opponent, seeds | win rate | paired vs control | CPU/game (worst) | worst decision | over clock |
|---|---|---|---|---|---|---|---|
| 0 | control: lookahead off (= v2) | F, 990000 | 0.7375 | (identical to v2, 295 W) | ~90 ms | | 0 |
| 1 | lookahead v1: gap 0.02, k 3, one sampled outcome, no CRN | F, 990000 | 0.7475 | +0.010 +-0.047 (47 vs 43) | 440 ms (1242) | 202 ms | 0 |
| 0' | control | fastF, 990000 | 0.7375 | | | | 0 |
| 2 | + dev-card leaf averaging + CRN | fastF, 990000 | **0.780** | **+0.0425 +-0.042** (45 vs 28) | 424 ms (1386) | 221 ms | **1** |
| 3 | 2 + safer clock guard (min 0.35 s, reserve 0.25 s, cost prediction) | fastF, 990000 | **0.775** | **+0.0375 +-0.042** (45 vs 30) | 391 ms (1091) | 132 ms | 0 |
| 4 | 3 with gap 0.05 | fastF, 990000 | 0.730 | -0.0075 +-0.045 (41 vs 44) | 452 ms (1217) | 132 ms | 0 |
| 5 | 3 with gap 0.01 | fastF, 990000 | 0.7625 | +0.025 +-0.040 (39 vs 29) | 353 ms (1027) | 129 ms | 0 |
| 6 | 3 with k 2 | fastF, 990000 | 0.750 | +0.0125 +-0.042 (40 vs 35) | 334 ms (1066) | 122 ms | 0 |
| **7** | **3 (final defaults)** | **real F, 500000** | **0.7825** | **+0.045 +-0.041** vs v2's 0.7375 there (45 vs 27) | 409 ms (1233) | 134 ms | 0 |
| 8 | 3 (final defaults) head-to-head | v2 submission, 990000 | 0.510 +-0.049 | | 460 ms (1216) | 129 ms | 0 |

Readings:
1. Modelling the opponent exactly is worth about +4 points against F (rows 2, 3, 7: three
   independent paired runs, two F implementations, two seed sets, all +0.0375 to +0.045).
2. The gain lives in close calls only. Widening the gap to 0.05 erases it (row 4): where the 1-ply
   margin is larger, the one-turn lookahead's own error outweighs its correction.
3. Against v2, which does not play like F, the lookahead is neutral (row 8). The gain comes from
   modelling F, not from search in general; against O or other teams expect about 0.
4. A lookahead is only as good as its noise control: the same search was a coin flip (row 1) until
   card draws were averaged exactly and the candidates shared random numbers (row 2).
