# vbot: a better learned value, judged by play

Setup for every row: v2's full agent (1-ply search with exact chance expectations, hand-set
`disc_me` -0.15, obot's opening), only the value weights change. 400 games, CPU clock on, 2
workers on the shared team machine. Unless noted the opponent is fast F (`mnm/bots/fastf`, F's
exact algorithm on fast primitives; v2 scores 295/400 against it and against the real F on these
boards) on seed0 990000, so every row is paired with v2's **295/400 = 0.738**.

Files: `agent.py` (v2's agent with `vb_*` module names), `vb_core.py` (v2's 74 features + 9
extras, appended so 74-feature weights remain a prefix; checked identical on the first 74 over
1,792 positions), `vb_gen.py` (league data), `vb_train.py`, `vb_roll.py` + `vb_train_roll.py`
(rollout-labelled successors and a ranking loss), `vb_pool*.json`, job scripts `vb_job*.sh`.

Extra features: best open settlement spot in our road network and one road out (ours and the
opponent's), production lost to the robber now (ours, theirs), the opponent's expected hidden VP
(dev cards in hand x unseen VP share), how many dice numbers we produce on, and the largest share of
our production on one number.

| # | value | data | val log-loss | wins / 400 | win rate | vs v2 (paired) |
|---|---|---|---|---|---|---|
| 0 | v2 (lv2a, logistic C=1) | F-vs-F, 906k positions | 0.4640 | 295 | 0.738 | = |
| 1 | C = 1e-4 (stronger L2) | same | 0.4653 | 296 | 0.740 | +1 |
| 2 | C = 1e-5 | same | 0.4868 | 287 | 0.718 | -8 |
| 3 | drop settlement/city/longest-road/army counts (collinear with VP) | same | 0.4648 | 299 | 0.748 | +4 |
| 4 | L1, C = 2e-4 | same | 0.4717 | 299 | 0.748 | +4 |
| 5 | lg74: league data, 74 features | league1: 4,200 games among F, v2, hbot, sbot3, obot, rulebot + mirrors (275k positions) | 0.5103 | 303 | 0.758 | +8 |
| 6 | F-vs-F + league, 74 features | 1.18M positions | 0.4921 | 291 | 0.728 | -4 |
| 7 | **lg83: league data, 83 features** | league1 | 0.5100 | **318** | **0.795** | **+23** |
| 7b | lg83 vs the real F, seed0 500000 (v2: 295/400 there) | | | 304 | 0.760 | +9 |
| 7c | lg83 head-to-head vs v2, seed0 990000 | | | 198 | 0.495 | |

| 8 | lg83b: lg83 refit on league1 + league2 (league2 adds lg83 itself to the pool; 8,400 games, 558k positions) | | 0.4981 | 308 | 0.770 | +13 |
| 8b | lg83b head-to-head vs v2 | | | 187 | 0.4675 | |

### Rollout-labelled successors and a ranking loss (vb_roll.py, vb_train_roll.py)

At 15% of v2's turn decisions in 400 games against fast F, hbot, rulebot and obot, each candidate
action's successor (up to 6: the search's top 3 and 3 random others; knights, Road Building and the
roll excluded) was played out 3 times by v2 and the same opponent: 11,667 successors in 2,283
decisions, 8,482 pairs of actions with different rollout values. The value is then refit on the
league outcome data plus (alpha) a soft log-loss on the rollout values and (beta) a pairwise
ranking loss within decisions.

Diagnostic: the outcome-fitted value orders two candidate actions the way the rollouts do in only
**56.5%** of pairs, and its argmax picks a rollout-best action in 55% of decisions. This is the
"argmax exploits model errors" problem measured directly.

| # | fit | pair agreement | vs fast F (990000) | vs v2 (990000) | vs real F (500000) | vs v2 (500000) |
|---|---|---|---|---|---|---|
| 9 | r11: alpha 1, beta 1 | 0.566 | 296 (0.740) | 184 (0.460) | | |
| 10 | **r03: alpha 0, beta 3** | 0.573 | **310 (0.775)** | **214 (0.535)** | **311 (0.778)** | 187 (0.4675) |

r03 over both seed sets: vs F 621/800 = 0.776 (v2 590/800 = 0.738, paired: +31 wins); head-to-head
vs v2 401/800 = 0.501.

Second rollout set (600 games, 17,374 successors; 29k in all), refit with alpha 0:

| # | fit | pair agreement | vs F | vs v2 990000 | vs v2 500000 | vs v2 300000 |
|---|---|---|---|---|---|---|
| 11 | **rr3: beta 3** | 0.571 | fast F 990000: **318 (0.795)**; real F 500000: **320 (0.800)** | 219 (0.548) | 202 (0.505) | 204 (0.510) |
| 12 | rr10: beta 10 | 0.573 | fast F 990000: 315 (0.788) | 197 (0.493) | 189 (0.473) | |
| 13 | **rr3, official catan_kit.evaluate**, seed0 600000 (v2 official: 229/300) | | **260/300 = 0.867 +-0.039**, 99 ms/game (worst 280), 0 errors, 0 over clock | | | |

**rr3 is vbot's result** (now the default in `agent.py`): vs F 898/1,100 = 0.816 over three seed
sets against v2's 819/1,100 = 0.745 on the same games (+79 paired wins, +7 points); head-to-head
vs v2 625/1,200 = 0.521.

## What helped, what did not

* Helped: training data from a league of different bots (+8 on its own), 9 extra features
  describing expansion room, robber damage, hidden-VP risk and dice spread (+15 on top), and above
  all a ranking loss on rollout-labelled successors, i.e. teaching the value to order the actions
  the search actually compares (r03 -> rr3 with twice the rollouts: head-to-head 0.501 -> 0.521,
  vs F +7 points over v2 in total).
* Did not help: L2/L1 regularisation, dropping collinear features, pooling the F-vs-F data back in
  (it dominates by count), more league data alone (lg83b), a heavy ranking weight (beta 10), and
  mixing soft rollout labels into the log-loss (r11).
* The diagnostic that explains the earlier failures: an outcome-fitted value agrees with 3-rollout
  Monte Carlo on the order of two candidate actions only 56-57% of the time. Fitting outcomes well
  (log-loss) says little about ranking the successors of one position, which is all a 1-ply search
  needs. Better predictors (MLP, phase interactions) played worse for the same reason.

Readings so far:
* Regularisation and dropping collinear features change nothing that matters (rows 1-4): the
  weights are not the problem the argmax exploits.
* League data helps a little on its own (row 5, +8) and the extra features on top of it more (row 7,
  +23 over v2 on these boards, +9 on fresh boards against the real F). Pooling the F-vs-F data back
  in hurts (row 6): F-vs-F positions dominate by count and pull the fit back to F's world.
* But head-to-head lg83 only ties v2 (0.495): the gain is against F, not general strength yet.
  CPU 112 ms/game (worst 673 ms), 0 over the clock.
