# Catan agent (team makenomistakes): handoff, methodology, progress, roadmap

Living document, kept current as work goes on. Written so that a
teammate can pick up the work from this file alone. Raw numbers for every run are in
`mnm/RESULTS.md`; each experimental bot keeps its own log in `mnm/bots/<bot>/RESULTS.md`.

Last update: 08:05 UTC (13:35 IST), 17 Oct 2026.

---

## 0. TL;DR for whoever picks this up

> **Update 14:25 IST (Divyaansh's machine).** New packages, named with a `-divyaansh`
> suffix because a teammate builds his own v6/v7 (rule: every new version from this line of work
> gets the suffix): `mnm/submit/v6-divyaansh` (MIX value + F-only lookahead) and
> **`mnm/submit/v6n-divyaansh` (MIX value, no lookahead; recommended upload)**. MIX = 50/50 logit mix
> of lvsb and vbot's rr3 (`mnm_value_mix1.json`). v6n: official 0.857 vs F (v5 0.827), held-out
> 0.8525 vs F (v5 0.831), **0.596 head-to-head vs the v5 package**, 0.7275 vs rulebot (v5 0.674),
> 105 ms/game. Uploaded by the team. `mnm/agent/mnm_core.py` is now the 83-feature core.
> Next: v7, selected by a league round robin (worse-half mean, as in the group stage), not by F.
>
> **Update 15:12 IST:** v6n-divyaansh is on the leaderboard at 0.843 / 0.728 (1st). Newer packages,
> each passing all gates: v7-divyaansh (opening refit away from F) and **v8-divyaansh (v7 + opening
> round 2 + win search; best on every gate, recommended upload)**. See RESULTS.md, last sections.

- **We are #1 on the public leaderboard** with submission #2 (= package **v5**): 0.792 vs F,
  0.628 vs O, mean 0.710. Uploads close **17:00 IST**; report due 17:30 IST (top 30 only).
- **Champion code** is `mnm/agent/` (development copy) and `mnm/submit/v5/` (the exact uploaded
  package, also `mnm/submit/v5.zip`). Its settings: self-play value `mnm_value_lvsb.json`, hand-set
  discard weight, refitted opening, F-only opponent-model lookahead (`mnm_config.json`).
- **All experiments run on the team machine** over SSH (section 3). Uploads are
  done by the team after the gates pass.
- **Nothing is running** (as of 13:55 IST).
  - The opening refit for v5's middle game finished: new weights `mnm_open_weights_v5a/v5b.json`, not yet play-tested.
  - Race 3 finished: no gain over lvsb.
  - All forks have finished.
- **Next steps with the best expected value**:
  - merge vbot's **rr3** value (official 0.867 vs F, against v5's 0.827 on the same games);
  - make the F detector decide from the first game's opening (section 8, items 1–2). Evidence says scoring uses short processes, which leave v5's F-lookahead off in about half of the scored games.
- **Where the logs are**: `mnm/RUN_INDEX.md` (every job, every log, key numbers), `mnm/RESULTS.md` (interpreted results), `mnm/runs/` (raw logs; not included in this repository), `mnm/bots/*/RESULTS.md` (each fork's log).

---

## 1. The task, in one page (full rules: `PROBLEM_STATEMENT.md`)

- 2-player Catan on catanatron 3.3.0 (pinned commit, patched by the kit), 10 VP, no player trades.
- Agent = `agent.py` with `class Agent: decide(obs, playable_actions) -> int` (an index). It runs in
  its own process; one process plays many games in a row. Adapting to the opponent is allowed.
- Hidden information: only the opponent's unplayed dev cards. `obs._game` is the harness's masked
  copy of the game (opponent's dev cards and deck order redrawn). We search on its `.state`.
- **CPU clock per game**: 300 ms + 12.5 ms per (non-forced) decision, max 1.5 s. Over it, the
  harness plays random moves for the rest of that game. A decision over 3 s kills the agent.
  Exceptions or illegal indices count as faults (over 2% of decisions disqualifies).
- Scoring: each upload plays 1,000 games vs F and 1,000 vs O, on a public board set (leaderboard)
  and a private set (decides the top-30 cut). Rank = mean of the two win rates, per team's best
  upload. Top 30 → groups of 10 → robustness = mean win rate over the worse half of the 9 opponents.
- Uploads: 7 scored, 10 total. A failed load does not use a scored slot.
- F = catanatron's ValueFunctionPlayer (`examples/f_agent.py`): a 1-ply greedy search over a
  hand-weighted 13-feature value. O = the organisers' trained bot, which beats F by some margin.
- Python 3.11, only numpy / scipy / scikit-learn / torch (CPU). No compiled code, no network, no
  subprocesses. The agent's folder is read-only on the scoring machine.

---

## 2. Status

### Leaderboard (public set)

| when (IST) | upload | package | vs F | vs O | mean | CPU ms/game | rank |
|---|---|---|---|---|---|---|---|
| ~12:50 | #1 | v2 | 0.763 ±0.026 | 0.559 ±0.031 | 0.661 | 97 | 5th |
| ~13:25 | #2 | v5 | **0.792** ±0.025 | **0.628** ±0.030 | **0.710** | 258 | **1st** |

The upload-to-package mapping is inferred from the numbers: v2 measured 0.763 / 95 ms locally, and
v5 is the only package that costs hundreds of ms. Next best at 13:25 was rvm #2: 0.758 / 0.632 /
0.695. Scored uploads used: 2 of 7.

### Packages (all in `mnm/submit/`, built by `mnm/tools/build_submission.py`)

| package | contents | official script vs F (300 games, seed0 600000) | held-out vs F (800 games, new seeds + new dice key) | CPU ms/game |
|---|---|---|---|---|
| v1 | learned value lv2a + discard weight, 1-ply | 0.675 (200 games, seed0 990000) | — | 93 |
| v2 | v1 + obot's opening (score fitted with F playing the middle game) | 0.763 | 0.759 | 95 |
| v3 | v2 + race-2 weight scales (r2-11) | 0.787 | 0.780 | 99 |
| v4 | v3 + opening refitted on v2's own middle game | 0.783 | — | 91 |
| **v5** | self-play value lvsb + discard weight + refitted opening + F detector with F-reply lookahead | **0.827** | **0.831** | 387 (worst 1,360) |

Every package passed the official script with 0 errors, 0 timeouts and 0 games over the clock.
v2's held-out 0.759 against its leaderboard 0.763 shows our local measurements are calibrated.

---

## 3. Infrastructure: how to operate

### Machines
- Experiments ran on the hackathon's team machine: AMD EPYC 9R14 (the scoring CPU), 8 cores,
  15 GB, Python 3.11 with the organisers' pinned catanatron 3.3.0 build, plus a 16-core laptop for
  later runs. Access details are omitted from this public copy.

### Working pattern and pitfalls
- **Job files**: write experiments as `mnm/jobs/<name>.sh` locally, sync, run with
  `~/r.sh 'bash mnm/jobs/<name>.sh'` or `~/bg.sh <name>.log 'bash mnm/jobs/<name>.sh'`. This avoids
  the four quoting layers (Git Bash → WSL → ssh → bash) that break inline JSON params.
- `pkill -f <pattern>` run through `~/r.sh` also matches the ssh shell's own command line and kills
  it (exit 255). Use `ps -eo pid,args | grep '[p]attern'` and kill by PID.
- `mnm/runs/` (data, logs, game records) lives only on the team machine. Weights fitted there must
  be copied back (rsync remote → local) to keep the repo complete.
- Never load two of our packages (`mnm/submit/vX`) in one arena process: they share module names
  (`mnm_open`, `mnm_core`), and Python loads the first copy for both. Use the dev agent
  `mnm/agent/agent.py` with params for the second bot. In scoring each agent has its own process,
  so this only affects tests.
- The arena builds a fresh agent every `--chunk` games (default 10). Anything that learns across
  games (the F detector) needs `--chunk 100` to behave as in a long-lived process.
- `catan_kit.evaluate` takes the path of an `agent.py`, not a zip. Upload the zip; test the folder.
- Uploading was done by the team through the organisers' upload script (details omitted).

---

## 4. Code map

| path | what it is |
|---|---|
| `mnm/agent/agent.py` | the champion agent (development copy). Profiles, learned value, 1-ply search, opening hook, F detector, F-reply lookahead, fallbacks. Params override `DEFAULTS`; a package's `mnm_config.json` is read at start-up. |
| `mnm/agent/mnm_core.py` | fast primitives: `copy_state` (7 µs vs 43 µs for `Game.copy`), `outcomes` (exact chance enumeration), `f_value` (F's value, checked equal to catanatron's `base_fn` on 3,595 positions, 4× faster), `features` (74), feature groups |
| `mnm/agent/mnm_open.py` + `mnm_open_weights_v2a.json` | obot's snake-draft opening (self-contained module), with the configuration score refitted on v2's own middle game |
| `mnm/agent/mnm_oppid.py` | F detector: replays each game's opening and checks the opponent's settlements against F's greedy pick |
| `mnm/agent/mnm_value_*.json` | fitted value weights: lv2a (F-vs-F; v1–v4), lvsb (v2 self-play; v5), and experiments (lv1, lv3, lv4a/b, lvsa/c/d, ph1); `mnm_mlp1.npz` |
| `mnm/agent/mnm_obcore.py` | old helper for the first opening module; no longer imported (harmless) |
| `mnm/tools/arena.py` | parallel arena with the harness's rules (masked view, CPU clock, random fallback, own `random` stream per agent) and per-game JSONL logs |
| `mnm/tools/summarize.py` | weakness report from arena logs: VP sources, game length, discards, robber, opening production edge, VP lead by turn, CPU by decision type |
| `mnm/tools/gen_data.py` | self-play / vs-F position data for value fitting (`--agent`, `--opp`, records the agent's seat) |
| `mnm/tools/train.py` | logistic value fit (game-level validation split; `--agent-seat-only`, `--phase`) |
| `mnm/tools/train_mlp.py` | MLP value fit (worse in play; kept for the record) |
| `mnm/tools/tournament.py` | round robin with win-rate matrix and robustness ranking |
| `mnm/tools/race.py` | league evolution by successive halving over feature-group weight scales (`--base` to mutate around a config) |
| `mnm/tools/build_submission.py` | packages a submission folder and zip (`--weights`, `--config`), refuses compiled files, checks it loads |
| `mnm/tools/trace.py` | replays one game with every decision's top candidates and values |
| `mnm/tools/check_core.py`, `check_oppid.py`, `debug_oppid.py` | correctness checks (fast value = engine's; detector accuracy) |
| `mnm/bots/fastf/` | F's exact algorithm on our fast primitives: same play in distribution, 55 ms vs 143 ms per game. Use it for development; confirm against the real F |
| `mnm/bots/{hbot,sbot,obot,mbot,vbot}/` | the forks' experimental bots and their RESULTS.md logs (section 5.9) |
| `mnm/jobs/*.sh` | every experiment we ran, re-runnable |
| `mnm/RESULTS.md` | the experiment log with all numbers |
| `mnm/RUN_INDEX.md` | generated index: every job script, every raw log, key numbers per log |
| `mnm/tools/run_index.py` | regenerates `mnm/RUN_INDEX.md` |
| `mnm/runs/` | raw logs pulled from the team machine (git-ignored; kept on disk) |

---

## 5. Methodology

### 5.1 Measure first
F vs F in our arena (280 games) showed F's weaknesses. It discards 8.6 cards a game to 7s, buys
0.85 dev cards a game, and takes largest army in only 3–5% of games. It wins on cities plus
longest road, and opening production edge predicts the winner.

### 5.2 Fast primitives
The clock gives about 12.5 ms per decision, and the engine's `Game.copy` pickles and deep-copies.
We copy states by hand, skip move generation at leaves, and re-implemented F's value exactly.
One successor evaluation costs about 45 µs against F's ~200 µs.

### 5.3 Learned value function (the core)
- V(s) = P(win | s): logistic regression on 74 hand-made features of the position from our seat.
  - Features: VP, production per resource with the robber, reachability, hand, dev cards, army and road status, ports, affordability flags, whose move and whether they have rolled, discard risk.
  - Data: positions sampled from whole games, labelled by the final winner, with a game-level validation split.
- Why it works: acting greedily on the value function of a fixed policy improves on that policy (the policy improvement theorem; rollout / approximate policy iteration). V fitted on F-vs-F games already beats F at 1-ply.
- **Linear on purpose**: an MLP predicted better (log-loss 0.4425 vs 0.464) but played at 0.345. A 1-ply argmax hunts for the model's errors on successor states the data never covered.
- **Hand-set term**: expected cards lost to a 7 (`disc_me`, −0.15 logit per card). The fit gives it about 0, because F-vs-F outcomes barely depend on discards, but without it the search ends turns on 8+ cards and loses 13 cards a game. That one term took us from 0.59 to 0.68.
- **Self-play value (lvsb)**: refitted on 5k games of v2 against itself. It wins head-to-head (0.555 vs v2), and as part of v5 it moved O from 0.559 to 0.628 on the leaderboard. Fitting on games against F, or mixing F data in, did not help.

### 5.4 Decision procedure (`Agent._decide`)
1-ply: every legal action is scored by the expected V of its successor. Steals are averaged over the victim's known hand, and dev-card buys over the unseen pile. Special cases:
- a knight is scored with its best robber move;
- Road Building is scored with its two greedy free roads;
- before rolling we roll, unless the robber blocks our own production and we hold a knight;
- a successor where we have won scores exactly 1.

Fallback chain: learned search → F's greedy choice → index 0. It has never failed in about 100k decisions.

### 5.5 Opening (obot)
- **Snake-draft lookahead**: P1 S1, P2 S1, P2 S2, P1 S2. The opponent is modelled as F's greedy pick: production + 4 × 2.778% per resource type. Each of our candidates is scored by a configuration score of the finished draft.
- **The score**: an asymmetric logistic model on opening features (production per resource, complementarity, ports, number spread, expansion room), fitted on games with randomized openings.
- **Refit on our own middle game**: the score was first fitted with F playing the rest of the game. Refitting it with v2 playing the middle game took v2 from 0.738 to 0.800.

### 5.6 Opponent identification and the F-only lookahead (v5)
- **Detector (`mnm_oppid`)**: after each opening, replay the draft from `state.action_records` and check whether each opponent settlement was F's best by production + variety.
  - Tolerance: 1e-4. Near-ties within ~4e-5 exist, because F's variety bonus uses 2.778% while a pip is 1/36, and F's reach term decides those.
  - Accuracy: F and fast F match 16/16, hbot (F's opening) 16/16, the rule bot 14/16, obot 8/16, v2 3/8.
  - Current rule: F once there are ≥6 checks and ≥97% match.
- **Lookahead (mbot)**: used on close calls, when the top two 1-ply candidates are within 0.02 P(win).
  - Follow the top 3 through the rest of our turn (greedy), then the opponent's roll (dice sums with identical payouts merged).
  - Then the opponent's turn exactly as F plays it, then score at the start of our next turn.
  - A dev-card candidate is averaged over the card types.
  - Common random numbers across candidates.
  - Clock guard: needs 0.35 s left, keeps 0.25 s in reserve, and spends at most 0.15 s per decision.
  - Effect: about +4 vs F, neutral otherwise, so it is used against F only.

### 5.7 Evaluation protocol
- **Develop against fast F**, with paired seeds: the same `--seed0` gives the same boards and dice for every variant.
- **Use two seed sets** (990000 and 500000) at 400 games each. One 400-game set can mislead by 5–8 points (sbot measured the same bot at 0.583 and 0.505).
- **Head-to-head against the champion, and pools** (`tournament`, `race`), as the proxy for O.
- **Before an upload**:
  1. the official `catan_kit.evaluate` on the package;
  2. a held-out run: `--seed0 7100000 --key heldout-key-not-used-for-tuning --chunk 100`, never used for any choice.
  - Gates: 0 errors, 0 games over the clock, worst game under ~1.3 s.

### 5.8 League evolution (`race`)
Mutate feature-group scale factors (vp, prod, build, dev, road, hand) and the discard weight around a base. Every candidate plays the same paired games against a pool; the worse half is dropped each round and the games double.

Results so far:
- races 1–2 gave about +3 vs F;
- only level head-to-head with the champion;
- the consistent direction: more weight on VP and on a hand that can build, less on building counts.

### 5.9 Parallel experiment branches (forks)
Each idea went to its own experiment branch with its own folder and uniquely named modules, at most 2 CPU workers on the shared machine, a deadline, and a RESULTS.md. The main line merged the winners.

| fork | idea | outcome |
|---|---|---|
| obot | opening lookahead + learned configuration score | biggest win: +4 (lookahead), +3.5–7.6 (learned score), +6 (refit on our middle game) |
| mbot | lookahead through F's exact replies | +4 vs F, neutral head-to-head → used against F only |
| sbot | deeper own-turn search | with the learned value −4 to −7 (maximisation bias); with F's value +0.4 ±3 on 1,000 fresh games |
| hbot | fixes to F's own value | plateau 0.688 (VP-card value, road race, win bonus); blocking terms hurt |
| vbot | value research (league data, 9 more features, pairwise ranking loss on rollout labels) | **rr3**: official script **0.867** vs F (v2 0.763, v5 0.827 on the same 300 games); 0.816 vs 0.745 for v2 over 1,100 paired games; 0.521 head-to-head vs v2 over 1,200 games. Done (13:50 IST) |

Insight from vbot: the outcome-fitted value orders candidate actions the same way as 3-rollout Monte Carlo only 56.5% of the time. Training the value with a pairwise ranking loss on rollout-labelled successor states (rr3) fixes part of that.

How to use rr3:
- `mnm/bots/vbot/` is self-contained, with v2's agent. The weights are `vb_value_rr3.json`, and the 83 features come from `vb_core.py`.
- `vb_core`'s first 74 features are identical to `mnm_core`'s (checked on 1,792 positions). To merge, replace `mnm/agent/mnm_core.py` with `vb_core.py` and copy the weights in; the older 74-feature weights keep working as a prefix.

---

## 6. Timeline (17 Oct, IST)

| time | step | vs F |
|---|---|---|
| 11:25 | start: read the kit, SSH to the team machine, arena + logging tools | |
| 11:40 | F vs F diagnosis (discards, no dev cards, army free) | F vs F 0.48–0.52 |
| 11:55 | fast primitives, exact F value | |
| 12:00 | LV1: logistic value on 14k F-vs-F games | 0.605 |
| 12:10 | hand-set discard weight (v1) | 0.683 |
| 12:15 | forks launched (hbot, sbot, obot) | |
| 12:20 | + obot opening (v2) | 0.738 (official 0.763) |
| 12:30 | MLP, phase value, policy iteration vs F: all rejected | |
| 12:35 | forks mbot, vbot launched; league race 1 | |
| 12:50 | upload #1 = v2 → leaderboard 0.763 / 0.559, 5th | |
| 13:00 | fast F; race 2; v3 (race weights) | official 0.787 |
| 13:10 | self-play value lvsb: best head-to-head | |
| 13:15 | obot's opening refit (+6); F detector; mbot lookahead merged; v5 | official 0.827, held-out 0.831 |
| 13:25 | upload #2 = v5 → leaderboard 0.792 / 0.628, **1st** | |
| 13:30 | opening refit for v5's middle game and race 3 launched; logging pass (RESULTS, ROADMAP, RUN_INDEX, logs pulled) | |
| 13:50 | vbot final: rr3 value (league data + 9 features + ranking loss on rollout labels) | official 0.867 (old opening) |
| 13:55 | race 3 (no gain, not adopted); opening refit fits written; logs pulled, index regenerated, handoff docs written | |

---

## 7. What did not work (do not repeat without a new idea)

| idea | result |
|---|---|
| MLP value | better log-loss, plays 0.345 |
| Phase-interaction value | better log-loss 0.4576, plays 0.660 (v2 0.738 on the same games) |
| Deeper own-turn search with the learned value (also "end-mode" leaves) | −4 to −7 points |
| Refit on our games vs F (lv3, lv4a, lv4b) | 0.64–0.67, no gain |
| Mixing F data into self-play data (lvsa) | 0.47 vs v2 |
| Second self-play round (lvsc, lvsd) | level with lvsb |
| Single weight nudges: settlement, road race, holding longest road, holding army | noise; the race term hurt (0.700) |
| hbot's blocking terms | −0.8 to −1.8 |

---

## 8. Next steps, in priority order

1. **F detector after the first game's opening.** Lower `OpponentID(min_checks=6)` to 2, keeping
   threshold 0.97 so any later mismatch switches it off.
   - Why: on the leaderboard v5 cost 258 ms a game, against 387 ms in one long process and 95 ms for v2 on both. So the lookahead ran in about 55% of scored games, which fits the organisers splitting 1,000 games into short processes. Detection now needs 3 games. That also explains leaderboard 0.792 vs held-out 0.831.
   - False positives cost little: the lookahead is neutral against non-F (0.51 vs v2).
   - Test: v5 vs F with `--chunk 4` (the short-process case), paired, with the old and the new rule.
2. **vbot's rr3 value inside v5's setup (top candidate for the next upload).**
   - Official script with the old opening and no F lookahead: 0.867 vs F, against v5's 0.827 on the same games.
   - Head-to-head: 0.521 vs v2 (+6 vs F on 800 paired games).
   - Test rr3 + refitted opening (+ the F-only lookahead) against v5's settings, head-to-head on two seed sets.
   - Also test it vs F paired with v5 (0.783/0.785 without the lookahead).
   - If it wins head-to-head, it replaces lvsb as the general profile.
   - A combination to try: rr3's features and ranking loss fitted on self-play data.
3. **Opening refit for v5's middle game** [data and fits done 13:55; play test pending].
   - Output: `mnm/agent/mnm_open_weights_v5a.json` (new data, held-out log-loss 0.5906) and `_v5b.json` (old + new).
   - Test with the dev agent and params `{"weights": "mnm_value_lvsb.json", "opening": {"open_mode": "lookahead", "open_score": "lin", "open_road": "f", "open_weights": "mnm_open_weights_v5a.json"}}`. The `opening` dict replaces the default one, so give all four keys.
   - Compare against v5's settings on paired sets: vs fast F on seed0 990000 and 500000, and head-to-head vs v5's settings.
4. ~~Race 3~~ done 13:55. Its winner loses to lvsb head-to-head (0.44), so weight-scale evolution is exhausted. Not adopted.
5. **Self-play data with the current opening and some exploration** (epsilon moves, varied openings); refit; test head-to-head vs v5.
6. **F-side lookahead tuning** (k, gap, budget): CPU is not scored, only the clock. mbot found that widening the gap to 0.05 hurt.
7. **Report** (4 pages, due 17:30): write it from RESULTS.md and this file. Method, design decisions with evidence, insights (better prediction ≠ better play; data cannot teach what the data-generating policy ignores; self-play for O), and the failures.

**Logging rule: log everything before proceeding.**
- After every experiment, update `mnm/RESULTS.md` (numbers) and this file (decisions, next steps).

## 9. Submission plan

- 5 scored uploads left. Each upload is an experiment against O, so change one thing at a time relative to v5 when possible.
- Upload a candidate only if it beats v5 on held-out games vs F **and** is at least level head-to-head vs v5's settings. It must also pass the official script with 0 faults.
- Leave a buffer before 17:00. The best upload counts, so a worse late upload costs nothing but a slot.

## 10. Decision log

- 11:45 linear value over hand-tuned weights: policy improvement theory, fast to fit.
- 12:10 hand-set discard weight: a 9-point gain the fit could not find.
- 12:30 MLP and phase models rejected despite better log-loss: play strength is the only criterion.
- 13:10 self-play value chosen as the general profile: best head-to-head, the proxy for O.
- 13:15 F-specific search only behind the detector: gains vs F, no risk vs O.
- 13:25 v5 uploaded (by the team) → #1.
- 13:35 detector first-game rule queued as the top next step (leaderboard CPU evidence).
  `mnm/tools/run_index.py` and `mnm/RUN_INDEX.md`; all remote run logs copied into `mnm/runs/`.
- 13:50 rr3 becomes the top candidate for the next upload (pending tests inside v5's setup).
- 13:55 work continues on a second machine (same team machine for runs). mnm_core replaced by vbot's 83-feature
  vb_core (74-feature fits still load as a prefix); agent gains a "mix" mode (logit mix of fits) and
  an `oppid_min_checks` param. Arena measured at ~7 s per 400 games with 8 workers.
- 14:00 batch 1 (fresh seeds): the 50/50 logit mix of lvsb and rr3 (MIX) beats v5's profile 0.590 /
  0.585 and F 0.850 / 0.835 (v5 0.750 / 0.790). rr3 alone 0.545 / 0.510 head-to-head. Opening v5a loses
  head-to-head (0.4725 / 0.4925): rejected.
- 14:00 batch 2: no other weight or ensemble beats MIX head-to-head; MIX vs v5 over 1,600 games 0.579.
  MIX (folded into `mnm_value_mix1.json` by `mnm/tools/merge_mix.py`) is the v6 value candidate.
- 14:00 policy-iteration round started on MIX: self-play outcome data (`data_selfmix.npz`) and
  rollout-ranked successors with MIX as the rollout policy (`mnm/tools/roll.py` -> `roll_m1.npz`),
  fits lvsm / rrm / rrn queued (`mnm/jobs/v6_g2.sh`) with batch 4.
- 14:10 package checks (`mnm/jobs/v6_pkg.sh`): v6 (MIX + lookahead) and v6n (MIX only) both pass;
  the lookahead adds nothing with MIX (batch 3 and the gates), so v6n is the recommended upload.
- 14:15 team rule: every new version gets a `-divyaansh` suffix on the team machine (a teammate is
  making his own v6/v7); v6/v6n renamed to v6-divyaansh / v6n-divyaansh.
- 14:20 v4_mnm_tuned (a local-only package: v1 agent + old opening + CEM-tuned weights) copied as
  `mnm/bots/v4_mnm_tuned-divyaansh` (modules renamed tn_*) and tested (`mnm/jobs/v4tn_test-divyaansh.sh`).
- 14:25 user: make sure the agents are not overfitted to F (the group stage is a round robin against
  other teams). v7 is selected by head-to-head vs v6n and a league round robin, F only as a check.
- 14:45 v7 value candidates (policy iteration on MIX: lvsm, rrm, rrn and mixes) all lose or tie
  head-to-head vs MIX: rejected. MIX stays.
- 14:50 opening refitted away from F (v7a/v7s/v7b) wins the league: v7b lifts v6n on 10 of 11
  opponents, worse-half mean 0.585 vs 0.571, mean 0.670 vs 0.655. Packaged as v7-divyaansh (MIX +
  v7b opening, no lookahead); gates `mnm/jobs/v7_pkg-divyaansh.sh`.
- 14:55 v7-divyaansh passes all gates (official 0.860, held-out F 0.850, vs v5 0.624, vs rulebot
  0.7275, 0 faults, ~100 ms/game); level with v6n head-to-head (0.509 over 2,800 games). Recommended
  upload for the group stage: v7-divyaansh (more robust in the league); v6n-divyaansh as the alternative.
- 14:57 leaderboard: v6n-divyaansh uploaded by the team -> 0.843 vs F, 0.728 vs O, mean 0.785, 1st
  (v5 0.792 / 0.628). Head-to-head gains over our own agents carried over to O (+10 points).
- 15:10 v8-divyaansh = MIX + opening v8o (refit on 45k games incl. a broad field) + win search (need 2,
  depth 3, 8 ms). Best package on every gate: official 0.870, held-out F 0.854, vs v7 0.525, vs v6n
  0.519, vs v5 0.6325, vs rulebot 0.7425, 119 ms/game. Recommended next upload.
- 15:30 v9 attempt (opening scores averaged across fits) loses to v8 by a pre-set rule: no v9. The
  cheap levers are exhausted; further selection on tests would fit noise.
- 15:33 fresh held-out set (seed0 9900000, key final-check-divyaansh): v8 beats v6n 0.514 and is +1 to +2
  on every row (F 0.866 vs 0.855, rulebot 0.755 vs 0.7325, v5 0.5925 vs 0.579). v8-divyaansh is final.
