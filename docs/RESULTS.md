# Experiment log (team makenomistakes)

All arena numbers: `python -m mnm.tools.arena`, seed0 990000 unless noted (paired boards: each board
played from both seats with the same dice), opponent F = `examples/f_agent.py`, CPU clock enforced
(300 ms + 12.5 ms/decision, max 1.5 s), team machine (AMD EPYC 9R14, the scoring CPU; shared, so
CPU numbers are slight overestimates). "Official" = `python -m catan_kit.evaluate`, the scoring script.
95% intervals are +-1.96 sqrt(p(1-p)/n).

## Baseline: what F does (F vs F, 280 games)

| | value |
|---|---|
| win rate of seat A | 0.479 +-0.059 (first seat 0.536, second 0.421) |
| mean game length | 70 turns |
| winner's points | 2.4 settlements + 5.6 from cities + 1.7 longest road + 0.1 army + 0.2 VP cards |
| dev cards bought per game | 0.85 |
| largest army | 3-5% of games |
| cards discarded to 7s per game | 8.6 |
| opening production edge +0.05/roll | win rate about 0.57 |
| CPU | 132 ms per game, 2.3 ms per decision |

Reading: F is a city + longest-road player that ignores development cards (its value function
scores a dev card at +10 against roughly -40 of lost "hand synergy"), so largest army is free, and
it hoards cards into 7s.

## Value-function agent (mnm/agent)

Method: V(s) = P(win | s) by logistic regression on 72-74 hand-made features of the position from
our seat (VP, production by resource with the robber, reachability, hand, dev cards, army/road
status, ports, affordability flags, whose move it is and whether they have rolled). Positions are
sampled from self-play games, labelled by the final winner. The agent plays the action whose
successor has the highest expected V: steals are averaged over the victim's known hand, dev-card
buys over the unseen pile; a knight is valued with its best robber move, Road Building with its two
greedy free roads; before the roll it rolls unless the robber blocks its own production and it holds
a knight. Justification: greedy action selection on the value function of a fixed policy improves on
that policy (policy improvement theorem), so V fitted to F-vs-F games should beat F.

| run | change | games | win rate vs F | CPU/game | notes |
|---|---|---|---|---|---|
| lv1 | logistic V, 72 features, fitted on 14k F-vs-F games (906k positions; val AUC 0.856, log-loss 0.464) | 400 | **0.605 +-0.048** | 86 ms | buys 4.4 dev cards/game, army in 44% of games, but discards 12.5 cards/game |
| lv2a | + discard-risk features (P(7 before we can spend) x cards lost), fitted | 400 | 0.593 +-0.048 | 86 ms | the fit gives them ~0 weight: in F-vs-F data, card loss barely moves the outcome |
| lv2a, disc -0.1 | discard weight set by hand to -0.1 logit per expected lost card (from the model's own value of cards: a settlement = 4 cards = +0.35 logit) | 400 | **0.683 +-0.046** | 86 ms | discards 13 -> 3.6/game; army 60%, longest road 68% |
| lv2a, disc -0.25 | same, -0.25 | 400 | 0.678 +-0.046 | | discards 2.5/game; flat optimum |
| **v1 (official)** | lv2a + disc -0.15, packaged as a submission, through catan_kit.evaluate | 200 | **0.675 +-0.065** | 92.7 ms (worst 290) | 0 errors, 0 over clock, load 0.00 s |
| lv3 | refit on F-vs-F + 6k LV1-vs-F games (both seats) | 400 | 0.640 +-0.047 | | not better; builds fewer cities (0.96 vs 1.66/game). A symmetric model on mixed-policy data blurs the two policies |
| mlp1 | MLP 74-64-32-1 on the F-vs-F data: val log-loss **0.4425** (better than logistic 0.464) | 400 | **0.345 +-0.047** | | far worse in play, 0.185 from the second seat: the argmax exploits the network's errors on successor states outside the data. Better prediction != better policy |

| v1 + obot opening | obot's snake-draft lookahead with a learned configuration score (see mnm/bots/obot/RESULTS.md), the rest of the game by the learned value | 400 | **0.738 +-0.043** | | first seat 0.78, second 0.695 (v1: 0.735 / 0.61) |
| v1, seeds 500000 | second seed set | 400 | 0.698 +-0.045 | | |
| v1 + obot opening, seeds 500000 | paired with the row above | 400 | **0.738 +-0.043** | | +4.0 on identical boards and dice |

| **v2 (official)** | v1 + obot opening, packaged, catan_kit.evaluate, fresh seeds 600000 | 300 | **0.763 +-0.048** | 94.8 ms (worst 230) | 0 errors, 0 over clock |
| lv4a | refit on F-vs-F + 8k v1-vs-F games, agent's seat only (no opening) | 400 | 0.650 +-0.047 | | policy iteration step 2: no gain over lv2a (0.683) |
| lv4b | same, both seats | 400 | 0.670 +-0.046 | | no gain |
| nudges on v2 | hand-set: settlement +0.2 / road-length race 0.16->0.40 / holding longest road +0.5 / holding army +0.35 | 4x400 | 0.745 / **0.700** / 0.738 / 0.735 | | v2 = 0.738 on the same games: nothing beyond noise; the race term hurts |
| ph1 | logistic with every feature also times game phase (vp_me+vp_op)/20: val log-loss **0.4576** (vs 0.464) | 400 | **0.660 +-0.046** | | second time a better predictor plays worse (v2 0.738, same games) |

### Round 1: v2 against every bot (tournament, 200 games per pair, seeds 770000)

| v2 vs | F | v1 | hbot | sbot (depth 3) | obot | rulebot (v0 rule bot) |
|---|---|---|---|---|---|---|
| v2 win rate | 0.815 | 0.605 | 0.665 | 0.730 | 0.685 | 0.680 |

Robustness (mean over the worse half of opponents) 0.650.

### Testing speed: fast F

`mnm/bots/fastf/agent.py` is F's exact algorithm on our fast primitives. fastF vs F 0.4825 +-0.049
(400 games). v2 wins 295/400 against both F and fastF on seeds 990000. It costs 55 ms a game
instead of 143 ms. Used for development runs; official checks use the real F.

### League evolution (mnm/tools/race.py): successive halving against a pool of bots

Candidates are v2 with each feature group's weights scaled (vp, prod, build, dev, road, hand) plus
the discard weight. All play the same paired games against the pool; the worse half is dropped each
round and the games double.

| race | pool | candidates | winner | winner vs pool | notes |
|---|---|---|---|---|---|
| race1 | F, v2, hbot, sbot3, obot, rulebot | v2 + 15 mutants (sigma 0.35) | c6: vp x1.94, prod x1.09, build x0.63, dev x0.84, road x1.54, hand x2.74, disc -0.31 | 0.684 over 900 games (v2 0.628 when cut, round 2) | race games vs v2: 0.55 |

c6 confirmation on games it was not selected on:

| | games | win rate | v2 on the same games |
|---|---|---|---|
| c6 vs F, seeds 990000 | 400 | 0.783 +-0.040 | 0.738 |
| c6 vs F, seeds 500000 | 400 | 0.735 +-0.043 | 0.738 |
| c6 vs v2, seeds 660000 | 400 | 0.530 +-0.049 | - |

### Public leaderboard (submission #1, v2 package; as reported by the team at about 12:50 IST)

| team | vs F | vs O | mean | CPU ms/game |
|---|---|---|---|---|
| hydengems | 0.750 | 0.636 | 0.693 | 213 |
| idharudharkardunga | 0.787 | 0.577 | 0.682 | 175 |
| catanfish | 0.763 | 0.596 | 0.679 | 185 |
| rvm | 0.741 | 0.593 | 0.667 | 156 |
| **makenomistakes (us)** | **0.763** | **0.559** | **0.661** | **97** |
| allhailclaude | 0.748 | 0.568 | 0.658 | 367 |

Reading: our F number matches our own measurement (0.755 pooled), so the arena is calibrated. O is
where we trail: an F-specific strength (largest army that F never contests, F's hoarding) transfers
only partly to a trained opponent. From here, selection is against strong, diverse pools (our own
agents included), not F alone.

## Afternoon (12:40 to 13:35 IST)

### Race 2 and confirmations (paired games)

Race 2 mutated around c6 (sigma 0.25) against fastF, v2, c6, hbot, rulebot. Finalists r2-11 (vp x2.41,
prod x1.04, build x0.54, dev x0.99, road x1.38, hand x3.29, disc -0.344) and r2-6 tied at 0.612.

| candidate | vs F 990000 | vs F 500000 | vs v2 (660000) |
|---|---|---|---|
| v2 | 0.738 | 0.738 | - |
| c6 | 0.783 | 0.735 | 0.530 |
| r2-11 (-> v3) | 0.765 | 0.770 | 0.530 |
| r2-6 | 0.778 | 0.773 | 0.500 |

Weight-scale evolution gains about +3 vs F but is only level with v2 head-to-head.

### Search with the learned value (sbot, final)

| variant | paired difference vs 1-ply |
|---|---|
| depth 2, end-mode leaves | -0.045 +-0.031 (pooled, two seed sets) |
| depth 3, end-mode leaves | -0.073 +-0.045 |
| depth 2, default stops | -0.037 +-0.031 |
| F's value, depth 3 vs depth 1, 1,000 fresh paired games | +0.004 +-0.030 |

Cause: the search chains trades into roads, which the model over-rates (maximisation bias). The same
bot scored 0.583 and 0.505 on two 400-game seed sets.

### Self-play value

| value | data | val log-loss | vs fastF (990000) | vs v2 (660000) |
|---|---|---|---|---|
| lvsa | F-vs-F + 5k v2-vs-v2 | 0.5031 | 0.735 | 0.470 |
| **lvsb** | 5k v2-vs-v2 only | 0.4884 | **0.755** | **0.555** |

lvsb has the worst log-loss of the three fits and plays best: fitting the value on strong-vs-strong
play is what matters, not prediction accuracy.

### Opening refitted on our own middle game (obot, final)

| v2 with opening weights | vs F 990000 | vs F 500000 |
|---|---|---|
| data-1 weights (F middle game), as merged | 0.738 | 0.738 |
| asymmetric refit on 16k games with v2's middle game (`v2a`) | **0.810** | **0.790** |
| symmetric refit (`v2s`) | 0.805 | 0.790 |

### Opponent-model lookahead (mbot, final)

| | mbot | v2, same games |
|---|---|---|
| vs real F, 500000 | 0.783 | 0.738 |
| vs fast F, 990000 | 0.775 | 0.738 |
| vs v2 head-to-head | 0.510 | - |

CPU 391-460 ms/game, worst game 1,233 ms, 0 over the clock with the final guard.

### F detector (mnm_oppid)

Matches of the opponent's opening settlements with F's greedy pick, 8 games each: F 16/16, fastF
16/16, hbot 16/16, rulebot 14/16, obot 8/16, v2 3/8 (after the near-tie tolerance fix; before it, F was
14/16).

### Round robin with the refitted opening (300 games per pair, seeds 3770000)

| row vs column | fastF | v2o | v4 | lvsb | lvsc | lvsd |
|---|---|---|---|---|---|---|
| v2o (v2 + new opening) | 0.773 | - | 0.453 | 0.487 | 0.450 | 0.467 |
| v4 | 0.783 | 0.547 | - | 0.457 | 0.520 | 0.473 |
| lvsb | 0.780 | 0.513 | 0.543 | - | 0.507 | 0.517 |
| lvsc (self-play of lvsb) | 0.803 | 0.550 | 0.480 | 0.493 | - | 0.523 |
| lvsd (self + self2) | 0.800 | 0.533 | 0.527 | 0.483 | 0.477 | - |

Robustness: lvsb 0.512, lvsc 0.499, lvsd 0.496, v4 0.483, v2o 0.457.

### v5 (lvsb + new opening + F-only lookahead)

| | games | win rate | CPU ms/game |
|---|---|---|---|
| lvsb + new opening vs F 990000 / 500000 | 400 + 400 | 0.783 / 0.785 | ~100 |
| v5 vs F 990000 / 500000 (arena chunks of 10: detector active ~70%) | 400 + 400 | 0.770 / 0.810 | 336 / 345 |
| v5 vs v4 head-to-head | 400 | 0.518 | |
| **v5 official script** (seed0 600000; v2 0.763, v3 0.787, v4 0.783 on the same games) | 300 | **0.827 +-0.043** | 387 (worst 1,360) |

### Held-out check: new boards (seed0 7100000) and a new dice key, 800 games, exact packages

| package | vs F | vs rulebot |
|---|---|---|
| v2 | 0.759 +-0.030 (leaderboard: 0.763) | 0.651 |
| v3 | 0.780 +-0.029 | - |
| **v5** | **0.831 +-0.026** | **0.674** |

No sign of overfitting to our seed sets; the arena predicts the leaderboard's F number.

### Leaderboard after upload #2 (v5)

| | vs F | vs O | mean | CPU ms/game | rank |
|---|---|---|---|---|---|
| makenomistakes #2 (v5) | 0.792 +-0.025 | 0.628 +-0.030 | 0.710 | 258 | 1st |
| makenomistakes #1 (v2) | 0.763 | 0.559 | 0.661 | 97 | |

O improved by 6.9 points: the self-play value carries over to a trained opponent. The leaderboard
CPU (258 ms against 387 ms in one long process; v2 97 vs 95) suggests the scoring splits games into
short processes, where the F detector (3 games of evidence) leaves the lookahead off about half the
time. That may also explain F 0.792 there against 0.831 held out.

### vbot (value research), reported 13:35

| value (v2's agent, old opening) | vs F (800 paired games) | vs v2 head-to-head |
|---|---|---|
| v2 (lv2a) | 0.738 | - |
| r03: 83 features, league data, ranking loss on 11.7k rollout-labelled states | 0.776 | 0.501 (800) |
| **rr3**: same with 29k rollout-labelled states (beta 3) | **0.798** | **0.521** (1,200) |
| beta 10 | - | 0.483 |

The outcome-fitted value orders candidate actions like 3-rollout Monte Carlo only 56.5% of the
time; training on rollout labels with a ranking loss fixes part of that.

### Race 3 (finished about 13:55 IST; job `mnm/jobs/race3.sh`, log `mnm/runs/race3.log`)

Setup: weight-group scales around lvsb with the refitted opening. Pool: fast F, v5 (lvsb + F-only lookahead), v4, lvsc, hbot, rulebot.

| candidate | vs pool (900 games) | fastF | v5 | v4 | lvsc | hbot | rulebot |
|---|---|---|---|---|---|---|---|
| cand 11 (vp x0.89, prod x1.08, build x0.89, dev x1.51, road x1.05, hand x0.95, disc -0.168) | 0.624 | 0.81 | **0.44** | 0.59 | 0.55 | 0.65 | 0.70 |
| cand 2 | 0.603 | 0.77 | 0.52 | 0.52 | 0.51 | 0.63 | 0.66 |
| cand 0 = lvsb (cut in round 1) | 0.567 (60 games) | | | | | | |

Reading:
- In the pool, v5 plays its general profile (its lookahead stays off against non-F bots), so "v5" is effectively lvsb.
- The winner beats the weaker bots more but loses to lvsb head-to-head (0.44 over 150 games).
- Weight-scale evolution has nothing more to give around lvsb. **Not adopted.**

### Opening refit for v5's middle game (finished about 13:55 IST; job `mnm/jobs/open_v5.sh`)

`ob_gen_v2.py` played 12,000 games: the explored seat played v5's general profile (lvsb, no lookahead), with its opening randomized, against fast F. The explored seat won 0.635 of them.

| fit | data | held-out log-loss | accuracy |
|---|---|---|---|
| F's view (production + variety) | new 12k | 0.6157 | 0.6625 |
| symmetric | new 12k | 0.5917 | 0.6844 |
| asymmetric -> `mnm_open_weights_v5a.json` | new 12k | 0.5906 | 0.6822 |
| asymmetric -> `mnm_open_weights_v5b.json` | v2's 16k + new 12k | 0.5935 | 0.6848 |

Not yet tested in play: next step is a paired test against v5's current opening weights (`v2a`).

### vbot final report (about 13:50 IST)

rr3 = v2's agent unchanged (search, discard -0.15, obot's first opening); only the value differs.
- Logistic on 83 features: v2's 74 plus 9 in `vb_core.py`:
  - best open settlement spot now and one road out, for both sides;
  - production lost to the robber;
  - the opponent's expected hidden VP;
  - dice-number count and concentration.
- Fitted on 8,400 league games among F, v2, hbot, sbot3, obot, rulebot and lg83.
- Then refit with a pairwise ranking loss (beta 3) on 29k successor positions, each labelled by 3 Monte Carlo rollouts.

| test | rr3 | v2 on the same games |
|---|---|---|
| **official catan_kit.evaluate, seed0 600000** | **0.867 +-0.039** (260/300) | 0.763 (229/300); v5 0.827 |
| vs F, three seed sets (fast F 990000, real F 500000, official 600000) | 898/1,100 = 0.816 | 819/1,100 = 0.745 |
| head-to-head vs v2 (990000, 500000, 300000) | 625/1,200 = 0.521 | - |
| CPU | 99 ms/game, worst 280-306 ms, 0 over the clock | |

What helped:
- league data: +8 wins per 400 games;
- the 9 features: +15 more;
- the rollout ranking loss: head-to-head 0.501 -> 0.521 with twice the rollout data.

Neutral or worse:
- regularization C = 1e-4 / L1: neutral; C = 1e-5: -8 wins;
- dropping the building counts: neutral;
- pooling F-vs-F data back in: -4 wins;
- more league data alone: 0.4675 head-to-head;
- soft rollout labels in log-loss: 0.460;
- beta 10: 0.483.

Files: `mnm/bots/vbot/` (agent.py, vb_core.py, vb_obcore.py, vb_open.py, vb_open_weights.json,
vb_value_rr3.json; tools vb_gen.py, vb_roll.py, vb_train.py, vb_train_roll.py), log
`mnm/bots/vbot/RESULTS.md`.

Insight: a 1-ply search needs the value to *rank the successors of one position* correctly. Log-loss
over random positions does not measure that, and the outcome-fitted value agrees with Monte Carlo on
pairwise orderings only 56-57% of the time. A ranking loss on rollout labels targets exactly that.

## v6 (from 13:50 IST, work on a second machine)

Setup changes: `mnm/agent/mnm_core.py` is now vbot's `vb_core.py` (83 features; the first 74 are
v2's, so 74-feature fits such as lvsb keep working as a prefix). `vb_value_rr3.json` copied to
`mnm/agent/mnm_value_rr3.json`. The agent takes `"mix": [[file, alpha], ...]`: the logits of several
linear fits are added with weights alpha, which is again one linear model
(`mnm/tools/merge_mix.py` folds it into one weights file; checked identical to 2e-16). The arena runs
400 games in about 7 s with 8 workers, so every row below is cheap.

### Batch 1 (job `mnm/jobs/v6_b1.sh`, fresh seeds 1210000 / 1220000, 400 games each)

General profile only (no F lookahead), opening v2a unless noted. "vs v5" = head-to-head against v5's
general profile (lvsb + v2a opening).

| candidate | vs v5, 1210000 | vs v5, 1220000 | vs fast F, 1210000 | vs fast F, 1220000 |
|---|---|---|---|---|
| v5's profile (lvsb) | - | - | 0.750 | 0.790 |
| rr3 alone | 0.545 | 0.510 | 0.8375 | 0.8125 |
| **MIX = 0.5 lvsb + 0.5 rr3** | **0.590** | **0.585** | **0.850** | **0.835** |
| lvsb + opening v5a | 0.4725 | 0.4925 | 0.7675 | 0.780 |

Reading: the mix beats both of its parts. rr3 alone gains vs F but only +2.75 head-to-head;
the mix gains +8.75 head-to-head and +7.25 vs F. Opening v5a loses head-to-head: rejected.

### Batch 2: mix weights and bigger ensembles (job `mnm/jobs/v6_b2.sh`, seeds 1230000 / 1240000)

| candidate | vs MIX | vs v5's profile | vs fast F |
|---|---|---|---|
| MIX (reference) | - | 0.575 / 0.565 | 0.8175 / 0.8375 |
| 0.7 lvsb + 0.3 rr3 | 0.495 / 0.470 | 0.540 / 0.560 | 0.815 / 0.820 |
| 0.3 lvsb + 0.7 rr3 | 0.4625 / 0.4875 | 0.535 / 0.565 | 0.845 / 0.8375 |
| lvsb, lvsc, rr3 thirds | 0.515 / 0.5025 | 0.5825 / 0.570 | 0.8025 / 0.8075 |
| 0.5 lvsb + 0.25 rr3 + 0.25 rr10 | 0.510 / 0.490 | 0.540 / 0.590 | 0.840 / 0.850 |
| quarters lvsb, lvsc, rr3, rr10 | 0.4775 / 0.500 | 0.570 / 0.5825 | 0.8325 / 0.845 |
| 0.4 lvsb + 0.4 rr3 + 0.2 lg83 | 0.485 / 0.5275 | 0.580 / 0.5775 | 0.845 / 0.840 |
| MIX, disc_me -0.10 | 0.4875 / 0.495 | 0.525 / 0.560 | 0.820 / 0.845 |
| MIX, disc_me -0.22 | 0.485 / 0.4825 | 0.5675 / 0.570 | 0.8325 / 0.8325 |

MIX vs v5's profile over four fresh seed sets:
0.590, 0.585, 0.575, 0.565 = 926/1,600 = **0.579**. No variant beats MIX head-to-head (best: the
lvsb/lvsc/rr3 thirds at 0.509 over 800 games, noise). The 50/50 weight and disc_me -0.15 stay.

### Batch 3: F-only lookahead and detector with the MIX value (job `mnm/jobs/v6_b3.sh`, real F)

MIX = `mnm_value_mix1.json`. Seeds 1250000 / 1260000, 400 games each. `--chunk 4` = a fresh agent
every 4 games (short scoring processes); `--chunk 100` = one long process.

| variant | 1250000 | 1260000 | pooled (800) | CPU ms/game (worst) |
|---|---|---|---|---|
| no lookahead, chunk 4 | 0.8175 | 0.8550 | 669 = 0.836 | 101-103 (378) |
| lookahead, detector min 6 checks (v5's rule), chunk 4 | 0.8200 | 0.8575 | 671 = 0.839 | 233-257 (1,186) |
| lookahead, detector min 2 checks, chunk 4 | 0.8250 | 0.8550 | 672 = 0.840 | 393-418 (1,469) |
| lookahead, detector min 2 checks, chunk 100 | 0.8250 | 0.8575 | 673 = 0.841 | 392-418 (1,469) |

Reading: with the MIX value the F lookahead adds +0.4 points (noise), against +4 with v2's value
(mbot). A better value leaves less for the opponent-model search to fix. The min-2 rule does turn the
lookahead on in short processes (CPU 393 vs 233 ms), with 0 games over the clock, but the worst game
reaches 1,469 ms of the 1,500 ms cap.

### Package v6-divyaansh: MIX + F-only lookahead, detector min 2 checks (job `mnm/jobs/v6_pkg.sh`)

Built on the team machine as `mnm/submit/v6` (before the naming rule; the local copy is
`v6-divyaansh/` and `v6-divyaansh.zip` at the repo root, identical files). Config
`{"vs_f": {"look": true}, "oppid_min_checks": 2}`, weights `mnm_value_mix1.json`.

| gate | v6-divyaansh | v5 on the same games |
|---|---|---|
| official `catan_kit.evaluate`, seed0 600000, 300 games | **0.843 +-0.041** (253/300), 377 ms/game, worst 1,210 ms, 0 over budget, 0 errors in 16,275 decisions, load 0.00 s | 0.827 |
| held-out vs real F (seed0 7100000, held-out key, 800 games), one process per 100 games | **0.8475 +-0.025**, 407 ms/game, worst 1,227 ms, 0 over clock | 0.831 |
| same, one process per 4 games | 0.846, 408 ms/game | (v5's detector off in short processes) |
| held-out head-to-head vs the v5 package | **0.595 +-0.034** (476/800) | - |
| held-out vs v0-rulebot | **0.724** (579/800) | 0.674 |

All gates pass. Upload candidate.

### Package v6n-divyaansh: MIX only, no F lookahead (config `{}`; same job)

| gate | v6n-divyaansh | v6-divyaansh | v5 |
|---|---|---|---|
| official script, seed0 600000, 300 games | **0.857 +-0.040** (257/300), 100.6 ms/game, worst 420 ms, 0 over budget, 0 errors in 17,025 decisions | 0.843 | 0.827 |
| held-out vs real F, 100 games per process | **0.8525 +-0.025**, 105 ms/game, worst 446 ms | 0.8475 | 0.831 |
| held-out vs real F, 4 games per process | 0.8525, worst 462 ms | 0.846 | |
| held-out head-to-head vs the v5 package | **0.596 +-0.034** (477/800) | 0.595 | - |
| held-out vs v0-rulebot | **0.7275** (582/800) | 0.724 | 0.674 |

Reading: the F lookahead adds nothing once the value is MIX (here -0.5 to -1.4 points, noise), and v6n
costs a quarter of the CPU with a worst game at 30% of the clock. **v6n-divyaansh is the recommended
upload**.

### v4_mnm_tuned (a teammate's local package) vs v6n and v5 (job `mnm/jobs/v4tn_test-divyaansh.sh`)

v4_mnm_tuned = v1's agent (lv2a value) + obot's first opening + 24 value weights tuned by CEM on win
rate vs F (`tools/tune_mnm.py`, not in this repo; claimed 0.789 vs F). Tested as a copy with its
modules renamed (`mnm/bots/v4_mnm_tuned-divyaansh`, tn_*), exact packages for v6n and v5. Fresh
seeds 1300000 / 1310000, 400 games each.

| | v4_mnm_tuned | v6n-divyaansh | v5 |
|---|---|---|---|
| vs real F | 0.8225 / 0.785 = **0.804** | 0.840 / 0.840 = **0.840** | 0.7975 / 0.750 = 0.774 |
| head-to-head vs v6n | 0.3825 / 0.3875 = **0.385** | - | |
| head-to-head vs v5 | 0.4525 / 0.4975 = 0.475 | | - |
| CPU ms/game | 86-88 | 101-108 | 345-348 |

Reading: tuning weights directly on the win rate against F buys F wins (+3 over v5) and loses
head-to-head to both general agents (0.385 vs v6n). This is the F overfitting the group stage would
punish; the strength measured against F alone ranked it above v5. It joins the league as a sparring
partner.

### Round robin of the bots we have (Divyaansh's laptop; job `mnm/jobs/rr_local-divyaansh.sh`)

Pruned to save time (the slow sbot3 and mbot and the near-duplicates v1, v2, v6 dropped).
Our versions run as profiles of the dev agent (packages would share module names inside the reused
worker processes). 200 games per pair, seed0 1500000, the tournament tool's robustness (mean over
the worse half of each bot's 8 opponents, PROBLEM_STATEMENT 9.1). 7,200 games in 99 s on 14 cores.

```
win rate of row vs column, 200 games per pair, seed0 1500000
                           F        rulebot          hbot          obot      vbot_rr3  v4_mnm_tuned            v4            v5        v6n-dv
F                          -         0.300         0.310         0.325         0.180         0.215         0.210         0.205         0.205
rulebot                 0.700             -         0.475         0.545         0.325         0.325         0.340         0.305         0.210
hbot                   0.690         0.525             -         0.585         0.320         0.350         0.385         0.375         0.275
obot                   0.675         0.455         0.415             -         0.270         0.315         0.360         0.365         0.250
vbot_rr3               0.820         0.675         0.680         0.730             -         0.515         0.550         0.485         0.455
v4_mnm_tuned           0.785         0.675         0.650         0.685         0.485             -         0.515         0.450         0.440
v4                     0.790         0.660         0.615         0.640         0.450         0.485             -         0.470         0.400
v5                     0.795         0.695         0.625         0.635         0.515         0.550         0.530             -         0.445
v6n-dv                 0.795         0.790         0.725         0.750         0.545         0.560         0.600         0.555             -

ranking (mean win rate; robustness = mean over the worse half of opponents)
  v6n-dv         robustness 0.565   mean 0.665
  v5             robustness 0.510   mean 0.599
  vbot_rr3       robustness 0.501   mean 0.614
  v4_mnm_tuned   robustness 0.473   mean 0.586
  v4             robustness 0.451   mean 0.564
  hbot           robustness 0.330   mean 0.438
  obot           robustness 0.299   mean 0.388
  rulebot         robustness 0.291   mean 0.403
  F              robustness 0.200   mean 0.244
(one pair's 95% interval is about +-0.069)   wall clock 99 s
```

Reading: v6n-divyaansh wins every matchup (lowest 0.545 vs vbot's rr3, its own half) and leads on
robustness by 5.5 points. v4_mnm_tuned (CEM-tuned on F) ranks below v5 and vbot on robustness
although it is close to them vs F.

### v7 value: one round of policy iteration on MIX (jobs `v6_g1.sh`, `v6_g2.sh`, `v7_h2h_local-divyaansh.sh`)

Data: 6,000 MIX-vs-MIX games (`data_selfmix.npz`, 377k positions, 83 features); 1,200 games of
rollout-labelled successors with MIX as the rollout policy against MIX itself (2 of 6 games), fast F,
lvsb, rulebot and rr3 (`mnm/tools/roll.py` -> `roll_m1.npz`, 41k successors in 7.9k decisions).
Fits: lvsm = outcome logistic on the self-play data (val log-loss 0.4653); rrm = vbot's ranking fit
(beta 3) on league + self-play outcomes and all three rollout sets (pair agreement 0.568 -> 0.576);
rrn = ranking fit on the new data only (0.574 -> 0.581).

Head-to-head vs MIX (= v6n's value): team machine seeds 1270000 / 1280000 + laptop 1330000 / 1340000,
400 games each; vs v5's profile and vs fast F on the team machine seeds.

| candidate | vs MIX (4 x 400) | mean | vs v5 | vs fast F |
|---|---|---|---|---|
| MIX (reference) | - | - | 0.5825 / 0.590 | 0.855 / 0.8475 |
| 0.5 lvsb + 0.25 rr3 + 0.25 rrm | 0.515 / 0.5125 / 0.4775 / 0.5075 | 0.503 | 0.560 / 0.5575 | 0.820 / 0.850 |
| 0.5 lvsb + 0.5 rrm | 0.4875 / 0.5125 / 0.490 / 0.5025 | 0.498 | 0.600 / 0.6175 | 0.8075 / 0.8425 |
| quarters lvsb, lvsm, rr3, rrm | 0.5075 / 0.4925 / 0.460 / 0.4975 | 0.489 | 0.605 / 0.570 | 0.825 / 0.865 |
| 0.25 lvsb + 0.25 lvsm + 0.5 rr3 (laptop only) | 0.530 / 0.490 | 0.510 | | |
| 0.5 lvsm + 0.5 rr3 | 0.440 / 0.4225 / 0.4425 / 0.4375 | 0.436 | 0.495 / 0.520 | 0.7775 / 0.8075 |
| 0.5 lvsb + 0.5 rrn | 0.4225 / 0.4175 / 0.4075 / 0.4125 | 0.415 | 0.490 / 0.490 | 0.745 / 0.7525 |
| 0.5 lvsm + 0.5 rrm | 0.3975 / 0.395 / 0.425 / 0.385 | 0.401 | 0.480 / 0.4825 | 0.7325 / 0.760 |
| lvsm alone | 0.365 / 0.3425 / 0.3625 / 0.355 | 0.356 | 0.4325 / 0.460 | 0.725 / 0.7525 |
| rrm alone | 0.3625 / 0.380 / 0.3375 / 0.3675 | 0.362 | 0.4475 / 0.430 | 0.750 / 0.735 |
| rrn alone | 0.3425 / 0.365 / 0.295 / 0.3175 | 0.330 | 0.4675 / 0.4175 | 0.6775 / 0.7025 |

Reading: the policy-iteration round failed. Every value fitted on MIX's own games plays far worse than
MIX (0.33-0.36 head-to-head, and below v5), and mixing them back in only returns to level. The
ranking fits agree slightly better with the rollouts (0.576-0.581 vs 0.568-0.574) and play much worse:
the third time in this project that a better offline metric meant worse play. A guess at the cause:
data from one strong policy covers a narrow set of positions, so the fitted weights extrapolate badly
on the successors the argmax compares; lvsb and rr3 were fitted on broader data (v2 self-play,
a league of 7 bots). MIX stays. MIX vs v5's profile over six fresh seed sets: 0.581.

### v7 opening refitted away from F (jobs `v7_open-divyaansh.sh`, `v7_open_test-divyaansh.sh`)

The opening score v2a was fitted on games against fast F. New data with obot's `ob_gen_v2.py`: the
explored seat plays v6n-divyaansh's middle game (MIX, no lookahead) against (A) v6n itself, 9,000 games
(explored seat wins 0.423), and (B) v0-rulebot, 5,000 games (0.618). Asymmetric fits: v7a = A+B,
v7s = A only, v7b = A+B + v2a's original 16k games vs fast F (30k games; val log-loss 0.6116 against
F's-view 0.6433). Tested with the MIX value on the laptop, 400 games per run.

| opening | vs v6n (4 seed sets, 1,600) | vs fast F (2 sets) | vs rulebot (2 sets) |
|---|---|---|---|
| v2a (v6n) | - | 0.860 / 0.8375 = 0.849 | 0.725 / 0.7425 = 0.734 |
| v7a | 0.5025 / 0.5175 / 0.505 / 0.5025 = 0.507 | 0.8425 / 0.8125 = 0.8275 | 0.7375 / 0.7375 = 0.7375 |
| v7s | 0.520 / 0.5225 / 0.5125 / 0.490 = 0.511 | 0.840 / 0.820 = 0.830 | 0.760 / 0.745 = 0.7525 |
| v7b | 0.515 / 0.5225 / 0.5025 / 0.5075 = 0.512 | 0.8425 / 0.830 = 0.836 | 0.740 / 0.755 = 0.7475 |

Reading: refitting away from F trades 1-2 points vs F for about +1 head-to-head and +0.5-2 vs rulebot.
Each difference is within noise; 11 of 12 head-to-head runs are at or above 0.500. League runs for
v7b and v7s follow.

### League (job `mnm/jobs/v7_league-divyaansh.sh`): 11 opponents, 400 games each, seed0 1400000

The group stage scores the mean over the worse half of the opponents, so candidates are compared on
that, F being one opponent among eleven. Same games for every column (paired).

| opponent | v5 (lvsb) | v6n (MIX) | v7b (MIX + v7b opening) | v7s (MIX + v7s opening) |
|---|---|---|---|---|
| real F | 0.7575 | 0.820 | 0.8325 | 0.825 |
| rulebot | 0.680 | 0.7125 | 0.7375 | 0.745 |
| hbot | 0.640 | 0.7675 | 0.7775 | 0.785 |
| obot | 0.695 | 0.7775 | 0.790 | 0.7825 |
| sbot3 | 0.640 | 0.7025 | 0.730 | 0.725 |
| v4_mnm_tuned | 0.530 | 0.595 | 0.5925 | 0.605 |
| v4 | 0.5175 | 0.6325 | 0.645 | 0.635 |
| lvsc | 0.550 | 0.5975 | 0.6075 | 0.5925 |
| rr3 | 0.4825 | 0.5525 | 0.5875 | 0.585 |
| v5 | 0.4975 (mirror) | 0.5475 | 0.5525 | 0.5725 |
| v6n | 0.4525 | 0.500 (mirror) | 0.5225 | 0.5075 |
| mean | 0.586 | 0.655 | **0.670** | 0.669 |
| worse-half mean (6 of 11) | 0.505 | 0.571 | **0.585** | 0.583 |
| mean without F | 0.569 | 0.639 | **0.654** | 0.653 |

Reading: the opening refitted away from F lifts v6n's value on 10 of 11 opponents (v7b) without
losing anything against F here (+1.25; the laptop's fast-F runs said -1.3: noise both ways).
v7b vs v6n head-to-head over 2,000 games: 0.514. v7b is packaged as v7-divyaansh.

### Package v7-divyaansh: MIX + v7b opening, no lookahead (job `mnm/jobs/v7_pkg-divyaansh.sh`)

| gate | v7-divyaansh | v6n-divyaansh | v5 |
|---|---|---|---|
| official script, seed0 600000, 300 games | **0.860 +-0.039** (258/300), 98 ms/game, worst 290 ms, 0 over budget, 0 errors in 17,066 decisions | 0.857 | 0.827 |
| held-out vs real F (800) | 0.850 +-0.025, 103 ms/game, worst 375 ms | 0.8525 | 0.831 |
| held-out head-to-head vs the v6n-divyaansh package | 0.496 +-0.035 (397/800) | - | |
| held-out head-to-head vs the v5 package | **0.624** (499/800) | 0.596 | - |
| held-out vs v0-rulebot | 0.7275 (582/800) | 0.7275 | 0.674 |

v7b vs v6n head-to-head over everything: laptop 1,600 games 0.512, league 400 games 0.5225,
held-out 800 games 0.496 = 1,425/2,800 = **0.509**. Reading: v7 is level with v6n against F and
rulebot, slightly better against the learned agents (v5 +2.8 held-out, league worse-half +1.4), and
within noise head-to-head. Both pass every gate; v7 is the more robust choice for the group stage.

### v8: win search, opening round 2 (jobs `v8_win_test`, `v8_win_cheap`, `v8_open`, `v8_open_test`, `league_local`; all `-divyaansh`)

**Win search** (`win_search` in agent.py, off by default): the 1-ply search takes every one-action win
(a won successor scores 1) but not one that needs a trade, Year of Plenty, Monopoly or a free road
first. When at most `win_need` points short, an iterative-deepening search over certain actions only
(no dev-card buys, robber moves, rolls, END_TURN) looks for a win this turn; the last action must be
one that adds points. v7's profile with and without it, laptop, 400 games per run:

| setting | vs v7 (4 sets: 1600000-1630000) | vs fast F (2 sets) | CPU ms/game (worst) |
|---|---|---|---|
| v7, no search | - | 0.8375 / 0.8525 | 115 (685) |
| need 3, depth 4, 25 ms | 0.505 / 0.505 / 0.505 / 0.510 = 0.506 | 0.845 / 0.8575 | 196 (1,376) |
| **need 2, depth 3, 8 ms** | 0.5025 / 0.5025 / 0.505 / 0.505 = 0.504 | 0.8425 / 0.8575 | 135 (1,088) |

Reading: a consistent half point (every run at or above v7), since it only changes positions with
a multi-step win this turn. The cheap setting keeps it at a third of the CPU.

**Opening round 2**: the explored seat plays v7-divyaansh's middle game against v7 itself (5,000),
the v5 package, vbot rr3, rulebot and fast F (2,500 each). Fits: v8o = all 45k opening games
(asymmetric, val log-loss 0.6159), v8n = the 29k non-F games (0.6181). MIX value, laptop:

| opening | vs v7 (4 sets: 1700000-1730000) | vs fast F (2 sets) | vs rulebot (2 sets) |
|---|---|---|---|
| v7b (v7) | - | 0.840 / 0.820 = 0.830 | 0.7325 / 0.6925 = 0.7125 |
| **v8o** | 0.5025 / 0.5225 / 0.510 / 0.500 = 0.509 | 0.8375 / 0.8175 = 0.8275 | 0.735 / 0.710 = 0.7225 |
| v8n | 0.505 / 0.525 / 0.5025 / 0.495 = 0.507 | 0.8325 / 0.805 = 0.819 | 0.7275 / 0.7325 = 0.730 |

**v8-divyaansh = MIX + v8o opening + win search (need 2, depth 3, 8 ms)**, built on the laptop.
League on the laptop, same seeds and opponents as above plus v7: real F 0.840, rulebot 0.7525, hbot
0.7775, obot 0.8025, sbot3 0.730, v4_mnm_tuned 0.5975, v4 0.640, lvsc 0.600, rr3 0.6025, v5 0.560,
v6n 0.5175, v7 0.500. Over the first 11: mean 0.6745 (v7 0.670, v6n 0.655), worse half 0.586
(v7 0.585, v6n 0.571). Reading: v8 is level with v7 head-to-head; the steps v6n -> v7 -> v8 are now
inside the noise of any one test.

### Package v8-divyaansh gates (job `mnm/jobs/v8_gates-divyaansh.sh`, team machine)

| gate | v8-divyaansh | v7-divyaansh | v6n-divyaansh | v5 |
|---|---|---|---|---|
| official script, seed0 600000, 300 games | **0.870 +-0.038** (261/300), 119 ms/game, worst 560 ms, 0 over budget, 0 errors in 16,871 decisions | 0.860 | 0.857 | 0.827 |
| held-out vs real F (800) | **0.854** (683/800), 124 ms/game, worst 638 ms | 0.850 | 0.8525 | 0.831 |
| held-out head-to-head vs the v7 package | **0.525** (420/800) | - | | |
| held-out head-to-head vs the v6n package | **0.519** (415/800) | 0.496 | - | |
| held-out head-to-head vs the v5 package | **0.6325** (506/800) | 0.624 | 0.596 | - |
| held-out vs v0-rulebot | **0.7425** (594/800) | 0.7275 | 0.7275 | 0.674 |

v8-divyaansh is the best package on every gate. v6n-divyaansh (uploaded by the team) scored 0.843 vs F
and 0.728 vs O on the public leaderboard (mean 0.785, 1st; v5 was 0.792 / 0.628).

### v9 attempt: averaged opening scores (job `mnm/jobs/v9_open_avg-divyaansh.sh`, laptop)

Rule fixed before the run (to avoid selecting on noise after many comparisons): v9 replaces v8 only
if it beats v8 head-to-head on seed sets never used before and loses nothing elsewhere. Candidates:
v8 with its opening score replaced by the average of opening fits (raw-unit weights averaged, as the
value mix does for the value): avg3 = v2a + v7b + v8o, avg2 = v7b + v8o. 400 games per run.

| opening (with v8's value and win search) | vs v8 (4 new sets: 1800000-1830000) | vs fast F (2 sets) | vs rulebot (2 sets) |
|---|---|---|---|
| v8o (v8) | - | 0.830 / 0.8775 = 0.854 | 0.7625 / 0.7525 = 0.7575 |
| avg3 | 0.490 / 0.480 / 0.495 / 0.495 = 0.490 | 0.825 / 0.8775 = 0.851 | 0.7575 / 0.740 = 0.749 |
| avg2 | 0.495 / 0.485 / 0.510 / 0.4925 = 0.496 | 0.830 / 0.880 = 0.855 | 0.770 / 0.750 = 0.760 |

Reading: no gain; by the rule v8 stays. The last three rounds (v7, v8, this) each moved head-to-head
by 1 point or less: the cheap levers (value mix, opening data, win search) are exhausted, and more
selection on test results would mostly fit noise. Remaining time goes to a check on a fresh held-out
set (seed0 9900000, key "final-check-divyaansh", never played before).

### Final check on a fresh held-out set (job `mnm/jobs/final_check-divyaansh.sh`, team machine)

Boards seed0 9900000 and dice key "final-check-divyaansh": played by no version before, used for no
choice. Exact packages, 800 games each, one process per 100 games.

| | v8-divyaansh | v6n-divyaansh (uploaded) | v7-divyaansh |
|---|---|---|---|
| vs real F | **0.866** (693/800), 122 ms/game, worst 553 ms | 0.855 (684/800), 102 ms | 0.8675 (694/800), 101 ms |
| vs v0-rulebot | **0.755** (604/800) | 0.7325 (586/800) | |
| vs the v5 package | **0.5925** (474/800) | 0.579 (463/800) | |
| head-to-head | v8 vs v6n **0.514** (411/800); v8 vs v7 0.5075 (406/800) | | |

Reading: v8's edge over v6n replicates on untouched data with the size measured before (0.514 here,
0.519 on the first held-out set; +1 to +2 points on every row): not an artefact of selection. v8 and
v7 are level. v6n's 0.855 here against 0.843 on the leaderboard: the arena stays calibrated.
**v8-divyaansh is the final candidate.**

### Overfitting check against 27 opponents (full write-up: `mnm/ZOO_REPORT-divyaansh.md`)

| opponents | n | v8 mean | v8 worse half | v9b mean | v9b worse half | v6n mean | v6n worse half |
|---|---|---|---|---|---|---|---|
| all 25 (without v6n, v7) | 25 | 0.825 | 0.710 | 0.827 | 0.716 | 0.815 | 0.688 |
| built unlike ours | 7 | 0.945 | 0.872 | 0.944 | 0.868 | 0.948 | 0.878 |
| F family | 7 | 0.904 | 0.847 | 0.904 | 0.847 | 0.898 | 0.834 |
| teammates / forks | 8 | 0.718 | 0.676 | 0.729 | 0.688 | 0.694 | 0.654 |
| our own line (v1, v4, v5) | 3 | 0.649 | 0.590 | 0.640 | 0.562 | 0.631 | 0.590 |

v8 vs v6n on the 25: better on 15, worse on 3, pooled 0.8245 vs 0.8143 (z +1.8). v9b-pranav vs v8: pooled 0.8257 vs 0.8245 (z +0.2); head-to-head 0.500 over 2,400 games. v8: 0 faults, 0 games over the clock in 10,000 games, worst game 1,086 ms.

### League for v9b-pranav (laptop, job `mnm/jobs/league_local-divyaansh.sh`, seed0 1400000)

v9b-pranav: real F 0.8425, rulebot 0.735, hbot 0.770, obot 0.7725, sbot3 0.7475, v4_mnm_tuned 0.640,
v4 0.6325, lvsc 0.6175, rr3 0.5825, v5 0.5975, v6n 0.540, v7 0.5225, v8 0.505.
Over the 10 opponents that are nobody's mirror (F .. v5): mean / worse half (5 of 10) = v9b 0.694 / 0.614,
v8 0.690 / 0.600, v7 0.685 / 0.597, v6n 0.6705 / 0.585. v9b vs v8 head-to-head over all 2,800 games: 0.501.
Reading: v9b and v8 are level; v9b is marginally ahead on every robustness measure (within noise).

### v0 (rulebot's rule bot) and v1 on the official script's 300 games (laptop, 16:45 IST)

Same boards as v2-v8's official runs (seed0 600000, 300 games), so the v0-v6 line in the deck is on
one scale. v0 `v0-rulebot`: **0.637** (191/300), 47 ms/game, 0 errors. v1 package: **0.640**
(192/300), 70 ms/game, 0 errors (its earlier 0.675 was 200 games on seed0 990000). Reading: the
first learned model was only level with the rule bot against F; the learned approach paid off in
the later steps (v2 0.763 ... v6 0.857).

Insights so far:
1. Policy improvement works: a plain linear value fitted to F's games beats F at 60%, with less CPU than F.
2. The biggest single fix was a term the data could not teach: discard risk. Outcome regression only
   learns what the data-generating policy's outcomes depend on.
3. Model capacity hurts when the model drives an argmax: the MLP predicts better and plays much worse.
4. The opening is worth more than any middle-game change, and its score must be fitted with OUR
   middle game playing the rest of the game (+6 points from the refit alone).
5. Fit on the play you will face: self-play data beat F-vs-F data for head-to-head strength and for
   O, even though it predicts worse.
6. A deterministic, known opponent can be exploited safely behind an identifier: F-only search
   gains about +4 vs F at no cost against anyone else.
7. Evaluation noise is the main enemy: one 400-game seed set can be off by 5-8 points, so every
   decision uses paired games on two seed sets and a held-out key before upload.
8. Train the value for the job the search gives it. A 1-ply search compares the successors of one
   position. A ranking loss on Monte Carlo rollout labels of exactly those successors (vbot's rr3)
   beat every outcome-fitted value: 0.867 vs F in the official script against v2's 0.763.
