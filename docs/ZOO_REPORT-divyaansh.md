# Overfitting check: v8-divyaansh against 27 opponents

17 Oct 2026, 16:05 IST. Divyaansh's laptop (16 cores). Job `mnm/jobs/zoo_test-divyaansh.sh`, raw logs
`mnm/runs/zoo_<agent>_vs_<opponent>-divyaansh.{txt,jsonl}`, summary `mnm/runs/zoo_<agent>-divyaansh.tsv`.

## Question

Is v8 good only against F and our own bots (the opponents it was developed and selected against), or
against bots built in other ways too? The group stage plays other teams' agents, which we cannot see.

## Method

- **27 opponents in four groups**, 200 or 400 games each, 10,000 games per agent:
  - built unlike our agents: catanatron's own random, weighted-random and victory-point players, its
    alpha-beta tree search (three settings) and Monte Carlo tree search;
  - F, and F with other styles: catanatron's tuned "contender" weights, 15% random moves, and four
    exaggerated weight sets (road rusher, army player, non-blocker, hoarder);
  - the v0 rule bot and our teammates' and forks' bots (F-value variants, depth-3 search, opponent-model lookahead,
    two league-trained values, a CEM-tuned bot);
  - our own earlier versions.
- **Opponents play off the clock** (`mnm/tools/arena_free.py`): the search bots think as long as they
  like (alpha-beta depth 2 then beats F 57%), so they play at full strength. Our agent keeps the
  harness's clock (300 ms + 12.5 ms per decision, at most 1.5 s).
- **Fresh boards and dice** (seed0 2000000, key "zoo-divyaansh"), never used for any choice. Every agent
  plays the same games, so columns are paired.
- Agents: **v8-divyaansh** (the candidate), **v9b-pranav** (teammate's package, tested the same way), and
  **v6n-divyaansh** (the current upload, 1st on the leaderboard at 0.843 vs F / 0.728 vs O) as the baseline.
- Each agent is run as the dev agent with its package's settings (identical code and weights).

## Results per opponent

| opponent | what it is | games | v8 | 95% CI | v8 seat 1 / seat 2 | v9b-pranav | v6n |
|---|---|---|---|---|---|---|---|
| **Built unlike ours** (catanatron's own players) | | | | | | | |
| random | uniform random moves | 400 | 1.000 | +-0.000 | 1.000 / 1.000 | 1.000 | 1.000 |
| weighted_random | random, weighted towards building | 400 | 1.000 | +-0.000 | 1.000 / 1.000 | 1.000 | 1.000 |
| vp_greedy | takes the move with the most victory points now | 400 | 1.000 | +-0.000 | 1.000 / 1.000 | 1.000 | 1.000 |
| alphabeta2 | alpha-beta tree search, depth 2, unlimited time | 400 | 0.850 | +-0.035 | 0.890 / 0.810 | 0.860 | 0.865 |
| sameturn_ab2 | alpha-beta over its own turn, depth 2, unlimited time | 400 | 0.860 | +-0.034 | 0.915 / 0.805 | 0.840 | 0.870 |
| alphabeta3p | alpha-beta depth 3 with pruning, unlimited time | 200 | 0.905 | +-0.041 | 0.900 / 0.910 | 0.905 | 0.900 |
| mcts25 | Monte Carlo tree search, 25 random playouts per move, unlimited time | 200 | 1.000 | +-0.000 | 1.000 / 1.000 | 1.000 | 1.000 |
| **F and F with other styles** | | | | | | | |
| F | F (catanatron ValueFunctionPlayer), the anchor | 400 | 0.838 | +-0.036 | 0.870 / 0.805 | 0.833 | 0.810 |
| F_contender | F with catanatron's tuned 'contender' weights | 400 | 0.830 | +-0.037 | 0.850 / 0.810 | 0.835 | 0.825 |
| F_eps15 | F playing a random move 15% of the time | 400 | 0.915 | +-0.027 | 0.915 / 0.915 | 0.917 | 0.912 |
| F_road | F x1000 on longest road (road rusher) | 400 | 0.993 | +-0.008 | 0.995 / 0.990 | 0.993 | 0.993 |
| F_army | F x1000 on dev cards and army (army player) | 400 | 0.873 | +-0.033 | 0.900 / 0.845 | 0.875 | 0.877 |
| F_noblock | F ignoring the opponent's production | 400 | 0.877 | +-0.032 | 0.900 / 0.855 | 0.873 | 0.868 |
| F_hoard | F that hoards cards (no discard penalty) | 400 | 1.000 | +-0.000 | 1.000 / 1.000 | 1.000 | 1.000 |
| **Teammates' and forks' bots** | | | | | | | |
| rulebot | hand-written rule bot (longest road) | 400 | 0.767 | +-0.041 | 0.765 / 0.770 | 0.762 | 0.765 |
| hbot | F's value with targeted fixes (fork) | 400 | 0.752 | +-0.042 | 0.810 / 0.695 | 0.760 | 0.708 |
| obot | learned opening + F's middle game (fork) | 400 | 0.792 | +-0.040 | 0.805 / 0.780 | 0.815 | 0.772 |
| sbot3 | depth-3 own-turn search with F's value (fork) | 200 | 0.725 | +-0.062 | 0.720 / 0.730 | 0.740 | 0.695 |
| mbot | 1-ply + lookahead through F's reply (fork) | 200 | 0.700 | +-0.064 | 0.750 / 0.650 | 0.745 | 0.680 |
| vbot_lg83 | logistic value fitted on league data (fork) | 400 | 0.705 | +-0.045 | 0.710 / 0.700 | 0.723 | 0.685 |
| vbot_rr3 | ranking-loss value rr3 (fork; half of our blend) | 400 | 0.615 | +-0.048 | 0.595 / 0.635 | 0.635 | 0.600 |
| v4_mnm_tuned | v1 agent with weights tuned by CEM against F (teammate) | 400 | 0.682 | +-0.046 | 0.700 / 0.665 | 0.655 | 0.650 |
| **Our own line** | | | | | | | |
| v1 | our v1 | 400 | 0.725 | +-0.044 | 0.740 / 0.710 | 0.733 | 0.688 |
| v4 | our v4 | 400 | 0.632 | +-0.047 | 0.630 / 0.635 | 0.625 | 0.615 |
| v5 | our v5 (uploaded #2) | 400 | 0.590 | +-0.048 | 0.635 / 0.545 | 0.562 | 0.590 |
| v6n | v6n-divyaansh (uploaded #3, leaderboard 1st) | 400 | 0.492 | +-0.049 | 0.505 / 0.480 | 0.532 | 0.500 |
| v7 | v7-divyaansh | 400 | 0.500 | +-0.049 | 0.520 / 0.480 | 0.540 | 0.512 |

95% interval: +-0.035 to +-0.049 at 400 games, +-0.06 at 200. Robustness in the group stage = mean
over the worse half of the opponents.

## Summary by group

| opponents | n | v8 mean | v8 worse half | v9b mean | v9b worse half | v6n mean | v6n worse half |
|---|---|---|---|---|---|---|---|
| all 25 (without v6n, v7) | 25 | 0.825 | 0.710 | 0.827 | 0.716 | 0.815 | 0.688 |
| built unlike ours | 7 | 0.945 | 0.872 | 0.944 | 0.868 | 0.948 | 0.878 |
| F family | 7 | 0.904 | 0.847 | 0.904 | 0.847 | 0.898 | 0.834 |
| teammates / forks | 8 | 0.718 | 0.676 | 0.729 | 0.688 | 0.694 | 0.654 |
| our own line (v1, v4, v5) | 3 | 0.649 | 0.590 | 0.640 | 0.562 | 0.631 | 0.590 |

## Reading

1. **No sign of overfitting to F.** v8 beats the full-strength alpha-beta searchers (0.85-0.905) by
   about as much as it beats F (0.838), and beats F's other styles by more (0.83-1.00). An agent tuned
   on F's weaknesses would drop against bots that think differently; v8 does not. The CEM-tuned
   v4_mnm_tuned is the counter-example in the field: close to us against F, but v8 beats it 0.682.
2. **No blind spot.** v8 wins every matchup except the mirror-like ones (v6n 0.492, v7 0.500: same
   value, only the opening differs). Its lowest real margins are against the strongest learned
   agents (rr3 0.615, v5 0.590, v4 0.632): exactly where we expect other teams' best agents to be.
3. **Both seats work.** v8 wins from the second seat as well (0.48-1.00; the usual first-seat edge of
   Catan is 3-8 points here).
4. **v8 vs v6n:** better on 15 of 25 opponents, worse on 3 (all within 1.5 points), pooled 0.8245 vs
   0.8143 (z = +1.8). The gain comes from the stronger opponents (teammates' bots +2.4, worse half +2.2),
   not from F alone.
5. **v9b-pranav vs v8: a tie.** Pooled 0.8257 vs 0.8245 (z = +0.2), better on 11, worse on 7. Head-to-head
   v9b vs v8 over 2,400 games (fresh seeds 1,600 + held-out 800): 0.500. v9b is a little better against
   the forks and v6n / v7 (+2 to +4), a little worse against v5 and v4_mnm_tuned (-2.8, -2.8).
6. **Clock and faults:** v8 used 130-151 ms per game, worst game 1,086 ms (against a 1,500 ms cap),
   0 games over the clock, 0 faults in 10,000 games. Same for v9b.

## Caveats

- No opponent here is another team's agent; this field is as broad as we could build in the time.
  Its weakness: no neural or self-play-RL agent (O is one, and v6n gained most there: +10 points).
- catanatron's greedy-playouts player was dropped: it starts its own worker processes, which the
  harness forbids (285 errors in a 14-game probe). MCTS made 17 errors in 200 games (random moves
  played for it); it loses either way.
- The first run of the four exaggerated F variants was invalid: catanatron's `get_value_fn` ignores
  custom weights for F's value function. The wrapper now builds the value function itself, and those
  rows were rerun (the numbers above are the valid ones).

## Verdict

v8-divyaansh is robust: no dependence on F, no losing matchup, stable across seats, safe on the
clock. It is a modest but real step over v6n against the stronger opponents. v9b-pranav plays at the
same level as v8; nothing here separates them.
