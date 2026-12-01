# obot: opening placement experiments

All runs: `python -m mnm.tools.arena --a mnm/bots/obot/agent.py --b examples/f_agent.py`,
seed0 990000 (paired boards and dice, each board played from both seats), public kit dice key,
2 workers on the team machine (AMD EPYC 9R14), CPU clock on. Win rates are A (obot) vs F, with a
95% interval. Opening production is expected cards per roll after the four initial settlements.

The middle game is always F's value function in the fast search (ob_core), so differences between
rows come from the opening alone.

## Opponent model check

`ob_opening.f_pick` (argmax production + 4 x 2.778% per resource type, lowest node id on ties)
predicts F's real opening pick in 749 / 800 opening settlements (93.6%, 200 boards). The misses
are exact production ties that F breaks with its small terms (reach, tiles, starting hand).
`choose()` costs 2.8 ms mean, 9 ms max per opening settlement decision.

## Runs

| # | variant | params | games | win rate vs F | opening prod A / B | init_settle CPU | note |
|---|---------|--------|------:|---------------|--------------------|-----------------|------|
| 1 | baseline: F's own opening | `{"open_mode": "greedy_f"}` | 400 | 0.533 +-0.049 | 0.601 / 0.601 | 1.7 ms | middle game alone is F-level (+3% within noise) |
| 2 | snake lookahead, F's criterion | `{"open_mode": "lookahead"}` | 400 | 0.565 +-0.049 | 0.606 / 0.589 | 3.5 ms | +0.017 production edge; first seat 0.62, second 0.51 |
| 3 | baseline, seeds 500000 | `{"open_mode": "greedy_f"}` | 1000 | 0.514 +-0.031 | 0.602 / 0.602 | 1.6 ms | second seed set, paired with 4 and 5 |
| 4 | lookahead, F's criterion, seeds 500000 | `{"open_mode": "lookahead"}` | 1000 | 0.557 +-0.031 | 0.606 / 0.593 | 3.8 ms | +4.3 over row 3 on identical boards and dice |
| 5 | lookahead, learned score (data 1), seeds 500000 | `{"open_mode": "lookahead", "open_score": "lin"}` | 1000 | 0.590 +-0.031 | 0.595 / 0.603 | 4.9 ms | +7.6 over row 3 with LESS production: far less sheep (0.081 vs 0.148), more wheat/ore/brick |
| 6 | lookahead, learned score (data 1), seeds 990000 | same as 5 | 1000 | 0.616 +-0.030 | 0.595 / 0.600 | 4.9 ms | confirms 5; first seat 0.684, second 0.548 |

| 7 | + roads aimed at the best open spot, seeds 500000 | `+ "open_road": "spot"` | 1000 | 0.605 +-0.030 | 0.595 / 0.603 | 4.9 ms | settlements identical to row 5: roads alone +1.5 |
| 8 | same, seeds 990000 | as 7 | 1000 | 0.617 +-0.030 | 0.595 / 0.600 | 4.9 ms | vs 0.616 in row 6: roads neutral here; pooled +0.8 |
| 9 | refit on data 1+2 (24k games), spot roads, seeds 500000 / 990000 | `"open_weights": "ob_open_weights2.json"` | 2 x 1000 | 0.616 / 0.623 (pooled 0.620) | 0.597 / 0.603 | 5.0 ms | pooled +0.9 over rows 7-8 |
| 10 | prefilter top 28 instead of 16 | `+ "open_top": 28` | 2 x 1000 | 0.614 / 0.624 (pooled 0.619) | same openings | 12.2 ms | no change: the prefilter does not bind; keep 16 |
| 11 | HELD-OUT seeds 300000: F's opening | `{"open_mode": "greedy_f", "open_road": "f"}` | 1000 | 0.509 +-0.031 | 0.603 / 0.603 | 1.6 ms | never used for any choice |
| 12 | HELD-OUT seeds 300000: best (row 9 settings, the defaults) | `{}` | 1000 | **0.654 +-0.030** | 0.599 / 0.603 | 4.9 ms | **+14.5 over row 11** on identical boards and dice |
| 13 | vs the rule bot (rule-based, not F): F's opening | `{"open_mode": "greedy_f"}` | 400 | 0.363 +-0.047 | 0.600 / 0.607 | | rulebot beats an F-level player 64% |
| 14 | vs v0-rulebot: best opening | row 9 settings | 400 | 0.440 +-0.049 | 0.596 / 0.607 | | +7.7: the gain holds against an opponent the model does not predict |

Data 3 (12,000 more on-policy games, RED opening with the weights-2 lookahead) gives weights 3
(36k games: val log-loss 0.6064 vs 0.6401 for F's view).

## Refit for the main bot's middle game (v2 = mnm/agent at 12:34 IST, frozen in v2copy/)

`ob_gen_v2.py`: 16,000 games, seat A is v2 (through ArenaSeat: masked view, clock) and B is fast F.
A's opening settlements: 50% uniform among F's top 10, 20% uniform among the top 5 of the
weights-2 lookahead, otherwise v2's own pick; B explores 30% among F's top 10. v2 won 60.5%.
Held-out fit quality (15% of games): F's view log-loss 0.6175 (acc 0.656), symmetric 0.5965
(0.679), asymmetric 0.5918 (0.685).

Under v2 the score changes character: our production weighs +7.4 per unit (was +4.2), wheat +2.5,
sheep turns positive (+1.3, v2 buys 6 development cards a game), expansion room +2.8, and the
opponent's 2:1 port synergy (+6.0) and best open spot (+4.5) weigh heavily against us: denial
matters. v2's openings now carry 0.112-0.116 sheep instead of 0.079.

Tests inside `v2test/` (v2 with this module as mnm_open.py), against real F, 400 games each:

| weights | roads | seeds 990000 | seeds 500000 |
|---------|-------|-------------:|-------------:|
| v2 as merged (data 1 weights) | F | 0.7375 (= main's 0.738) | 0.738 (main's run) |
| weights 3 (F middle game, 36k games) | F / spot | 0.760 / 0.7625 | |
| v2 data, symmetric (`ob_open_weights_v2s.json`) | F / spot | 0.805 / 0.790 | 0.790 |
| v2 data, asymmetric (`ob_open_weights_v2a.json`) | F / spot | **0.810** / 0.800 | **0.790** |

Pooled over both seed sets: asymmetric 0.800, symmetric 0.798, as merged 0.738. Spot roads do
not help under v2 (-1 to -1.5, noise). 0 games over the clock throughout.

## Learned opening score (data 1)

`ob_gen.py`: 12,000 games, both seats F-like (obot with F's opening and F's middle game), each
opening settlement with probability 0.6 uniform among the 10 best by F's criterion. At the first
roll each side's OPEN_FEATURES are recorded; `ob_train.py` fits logistic P(first seat wins) on the
difference of the two sides' features (15% of games held out).

* production + variety only (F's view of an opening): val log-loss 0.6396, accuracy 0.630
* all 18 features: val log-loss 0.6181, accuracy 0.659 (C = 0.1; flat across C = 0.03 to 3)

Weights per unit of production (a 6 or 8 tile is 0.139): total production +4.3, min(wood, brick)
+5.2, min(wheat, ore) +4.0, min(sheep, wheat, ore) +2.1, best two open spots two roads away +2.1,
2:1 port x its resource's production +3.8, wheat +1.2, ore +1.2, wood +0.85, brick +0.73,
sheep -0.87, largest single-tile share -0.85, 3:1 port +0.37 per port, distinct numbers -0.07 each,
resource variety +0.34 per type. First-seat intercept +0.035.

Reading: complementarity (being able to build roads, cities, development cards from your own
production) is worth as much as raw production, and F's variety bonus over-values sheep.
