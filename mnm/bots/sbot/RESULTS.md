# sbot: search under the CPU clock

All runs: `python -m mnm.tools.arena --a mnm/bots/sbot/agent.py --b examples/f_agent.py`, on the
team machine (AMD EPYC 9R14, the scoring CPU, shared with other jobs), 2 workers, the kit's public
dice key. Seeds `--seed0 990000` unless noted, so rows with the same seed set are paired games.
CI is the 95% normal interval. CPU is our agent's mean per game, the arena charging 0.7 ms per
decision for the observation transfer; the allowance is 300 ms + 12.5 ms/decision, max 1.5 s.
"Paired" differences compare the same game indices (same board, seats and dice) of two runs.

Rows #1-#10 ran with `"value": "f"`, the default then. The default is now `"value": "lv",
"depth": 1` (the best variant measured), so add `"value": "f"` to replay those rows.

| # | variant | params | games | seeds | win rate vs F | CPU/game | worst decision | notes |
|---|---------|--------|-------|-------|---------------|----------|----------------|-------|
| 1 | depth 1 (1-ply baseline) | `{"depth": 1}` | 400 | 990000 | 0.520 ± 0.049 | 66 ms | 22 ms | F's value, steals enumerated by the victim's hand. Level with F, as expected; half of F's CPU (fast copies) |
| 2 | depth 2 | `{"depth": 2}` | 400 | 990000 | 0.565 ± 0.049 | 189 ms | 106 ms | own-turn lookahead: discards/game 8.0 -> 4.6, roads 9.1 -> 10.5, trades 5.5 -> 7.0, longest road 50% -> 65% of games |
| 3 | depth 3 | `{"depth": 3}` | 400 | 990000 | 0.583 ± 0.048 | 346 ms | 101 ms | +6.3 points over depth 1 on the same games; dev buys 0.87 -> 0.45 and largest army 1% (F's value rates dev cards low) |
| 4 | depth 3 + seven risk | `{"depth": 3, "seven_risk": true}` | 400 | 990000 | 0.580 ± 0.048 | 371 ms | 101 ms | paired vs #3: -0.003 ± 0.011, only 5 games differ. In F's value a discard is nearly free (losing 4 of 8 cards also lifts the -5 penalty for holding >7), so pricing the 7 changes nothing. Kept as an option for a value that prices cards |
| 5 | depth 4, root_k 6 | `{"depth": 4, "root_k": 6}` | 400 | 990000 | 0.570 ± 0.049 | 332 ms | 122 ms | paired vs #3: -0.013 ± 0.024 (23 games differ). Chains longer than 3 own actions are rare; no gain. root_k pruning more than pays for the extra ply |
| 6 | depth 3, road_k 5 | `{"depth": 3, "road_k": 5}` | 400 | 990000 | 0.580 ± 0.048 | 359 ms | 112 ms | paired vs #3: -0.003 ± 0.009 (3 games differ): the best road is always in the 1-ply top 3. Width spent elsewhere |
| 7 | depth 1, learned value | `{"value": "lv", "weights": "sb_value.json", "depth": 1}` | 400 | 990000 | 0.275 ± 0.044 | 140 ms | 312 ms | main agent's weights as of 12:04 (`mnm_value.json` from data_f2, frozen as `sb_value.json`). It hoards: 24.4 discards/game (F 8), 2.75 settlements, 4.7 dev buys. 1 game over the clock: the full discard-set search on a 20-card hand took 312 ms, so the set search is now capped at 4 cards (`discard_max`). Depth-3 run with these weights stopped: the model is still being revised by the main agent |
| 8 | depth 3, no trade filter | `{"depth": 3, "trade_filter": false}` | 400 | 990000 | 0.575 ± 0.048 | 352 ms | 129 ms | paired vs #3: -0.008 ± 0.009 (3 games differ, all lost). The shortfall filter prunes nothing useful; kept on |
| 9 | **depth 3, confirmation** | `{"depth": 3}` | 1000 | 500000 | 0.505 ± 0.031 | 343 ms | 125 ms | fresh seeds. Same behaviour shift as #3 (discards 8.5 -> 4.3, longest road 60% vs 39%) |
| 10 | **depth 1, confirmation** | `{"depth": 1}` | 1000 | 500000 | 0.501 ± 0.031 | ~66 ms | ~22 ms | paired #9 vs #10: **+0.004 ± 0.030** (115 vs 111 games flipped) |

**Reading #1-#10.** With F's value at the leaves, own-turn search changes how the bot plays
(discards -45%, longest road 60-67% of games against 33-40%, +13% roads, half the dev buys) but
not how often it wins: +6.3 ± 4.9 points on the 400 games of seed0 990000, +0.4 ± 3.0 on 1000 fresh
games; pooled about +2 ± 2.5. Search maximises F's value harder, and F's value over-rates roads
and buildable nodes (1e3-1e4 a road against 1-10 for cards and dev cards), so the extra search
goes into the value's bias. Depth helps only as far as the leaf value is right, which makes the
learned value (#11-) the real test. Also: the 990000 vs 500000 gap (0.583 vs 0.505 for the same
bot, z ~ 2.7) is a warning that 400 games on one seed set can mislead by 5-8 points.

## Learned value at the leaves (coordinator's question: does depth beat 1-ply with LV?)

Value: the main agent's `LinearValue` with `mnm_value_lv2a.json` (copied as `sb_value_lv2a.json`)
and overrides `{"disc_me": -0.15}`; win check (10 actual VP scores 1.0); value always from our
seat; a knight is scored with its best robber placement and Road Building with its free roads
(`expand_forced`). Opening: 1-ply on the same value (no obot opening), in all rows.

| # | variant | params | games | seeds | win rate vs F | CPU/game | worst decision | notes |
|---|---------|--------|-------|-------|---------------|----------|----------------|-------|
| 11 | LV depth 1 | `{"value": "lv", "depth": 1}` | 400 | 990000 | **0.678 ± 0.046** | 101 ms | 103 ms | reproduces the main agent's 1-ply (0.673-0.683): the port is faithful. 3.1 discards, 6.0 dev buys, 3.1 knights a game |
| 12 | LV depth 2, "proper" stops | `{"value": "lv", "depth": 2}` | 400 | 990000 | 0.613 ± 0.048 | 365 ms | 127 ms | paired vs #11: **-0.065 ± 0.044** (28 up, 54 down). Roads 8.8 -> 10.2, dev buys 6.0 -> 5.1 |
| 13 | LV depth 3, "proper" stops | `{"value": "lv", "depth": 3}` | 400 | 990000 | 0.625 ± 0.047 | ~750 ms | | paired vs #11: **-0.053 ± 0.043** (29 up, 50 down). Same shift as #12 |

"proper": an explicit END_TURN is scored after END_TURN, a depth-limit horizon as the mid-turn
position. The max over many mid-turn horizon values picks up the model's optimistic errors
(maximisation bias), most for actions with many follow-ups (roads). Next: score every leaf as a
complete turn ("end" mode), so all plans are compared in the same currency.
| 14 | LV depth 2, "end" stops | `{"value": "lv", "depth": 2, "stop_mode": "end"}` | 400 | 990000 | 0.618 ± 0.048 | 401 ms | 126 ms | every plan scored as a complete turn (all leaves after END_TURN). Paired vs #11: **-0.060 ± 0.044** (28 up, 52 down). **1 game over the clock** (worst game 1500 ms): LV leaves cost ~2.5x F's |
| 15 | LV depth 3, "end" stops | `{"value": "lv", "depth": 3, "stop_mode": "end"}` | 400 | 990000 | 0.605 ± 0.048 | 630 ms | 132 ms | paired vs #11: **-0.073 ± 0.045** (28 up, 57 down). Worst game 1442 ms |

Scoring every plan as a complete turn does not rescue depth: #14/#15 match #12/#13. What all
deeper LV runs share is the shift in play: +1.5 roads and -0.7 dev buys a game against 1-ply
(10.2-10.4 against 8.8 roads; 5.1-5.3 against 6.0 dev buys; 2.2-2.4 against 3.1 discards).
| 16 | LV depth 2, no road chains | `{"value": "lv", "depth": 2, "inner_roads": false, "trade_for_roads": false}` | 400 | 990000 | 0.670 ± 0.046 | 271 ms | 105 ms | paid roads only as root actions, trades count as relevant only toward cities, settlements, dev cards. Paired vs #11: **-0.008 ± 0.038** (29 up, 32 down). The loss of #12-#15 disappears with the road chains (8.2 roads, 6.3 dev buys, 3.3 discards: the 1-ply profile), but nothing is gained either |

Fresh seeds, against fast F (`mnm/bots/fastf/agent.py`, F's algorithm on our primitives, 0.48 vs F):

| # | variant | params | games | seeds | win rate vs fast F | CPU/game | worst decision | notes |
|---|---------|--------|-------|-------|--------------------|----------|----------------|-------|
| 17 | LV depth 1 | `{"value": "lv", "depth": 1}` | 400 | 500000 | **0.698 ± 0.045** | 95 ms | 123 ms | 1-ply baseline on the fresh set |
| 18 | LV depth 2, "proper" | `{"value": "lv", "depth": 2}` | 400 | 500000 | 0.688 ± 0.045 | 355 ms | 122 ms | paired vs #17: -0.010 ± 0.043; pooled with #12: **-0.037 ± 0.031** |
| 19 | LV depth 2, no road chains | `{"value": "lv", "depth": 2, "inner_roads": false, "trade_for_roads": false}` | 400 | 500000 | 0.720 ± 0.044 | 259 ms | 99 ms | paired vs #17: +0.023 ± 0.040; pooled with #16: **+0.007 ± 0.028** |
| 20 | LV depth 2, "end" stops | `{"value": "lv", "depth": 2, "stop_mode": "end"}` | 400 | 500000 | 0.668 ± 0.046 | 394 ms | 122 ms | paired vs #17: -0.030 ± 0.044; pooled with #14: **-0.045 ± 0.031** |
| 21 | LV depth 2, "end", no road chains | `{"value": "lv", "depth": 2, "stop_mode": "end", "inner_roads": false, "trade_for_roads": false}` | 400 | 500000 | 0.700 ± 0.045 | 274 ms | 94 ms | paired vs #17: +0.003 ± 0.041 |

## Conclusions

1. **Search depth pays only as far as the leaf value is right.** With F's value, own-turn search
   (depth 3) changes the play a lot (discards -45%, longest road 60% of games against 39%, +13%
   roads, half the dev buys) and the win rate hardly: +0.4 ± 3.0 points over 1000 fresh paired
   games, about +2 ± 2.5 pooled with seed0 990000. Search maximises F's value harder; F's value
   over-rates roads.
2. **With the learned value, deeper own-turn search loses to 1-ply.** Depth 2: -3.7 ± 3.1
   ("proper" stops) and -4.5 ± 3.1 ("end" stops, every plan scored as a complete turn), pooled
   over two seed sets. Depth 3: -5.3 ± 4.3 and -7.3 ± 4.5 (seed0 990000 only). The cause is
   identified: every losing variant plays +1.5 roads and -0.7 dev buys a game. Search can now
   chain trades into roads (trade -> road, road -> road), and the model over-rates roads (road
   counts correlate with winning in F's games without causing it). Banning paid roads below the
   root removes the loss (+0.7 ± 2.8 "proper", +0.3 ± 4.1 "end") but gains nothing: 1-ply on this
   value already finds trade -> city/settlement through its affordability features.
3. The 1-ply policy-improvement step is where the gain is; deeper maximisation over an
   approximate V^F amplifies its errors (the optimiser's curse). Search would need a value fitted
   on the positions the search itself picks (our own games), not on F's.
4. Pricing a 7 at turn ends (seven_risk) does nothing with F's value: there a discard is nearly
   free (losing 4 of 8 cards also lifts F's -5 penalty for holding more than 7). Depth 4 and wider
   road or trade branching add nothing at depth 3.
5. Clock: LV leaves cost about 2.5x F's. LV depth 3 runs 600-750 ms a game, with worst games at
   1442-1500 ms and one game over the clock (#14). Any LV search past depth 1 needs a tighter
   budget (spend_frac about 0.08, max_decision_s about 0.05).
6. Measurement: the same F-value bot scored 0.583 ± 0.048 on seed0 990000 (400 games) and
   0.505 ± 0.031 on 500000 (1000 games). One 400-game seed set can mislead by 5-8 points.

**Best sbot variant: the defaults, `{"value": "lv", "depth": 1}`** (learned value lv2a with
`{"disc_me": -0.15}`; the same policy as the main agent's 1-ply). 0.678 ± 0.046 vs F (400 games,
seed0 990000), 0.698 ± 0.045 vs fast F (400 games, seed0 500000), about 100 ms of CPU a game,
worst decision about 120 ms, 0 games over the clock, 0 errors.
