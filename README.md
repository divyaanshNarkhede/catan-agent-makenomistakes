# Catan agent: team MakeNoMistakes

A 1-ply Catan agent with exact chance enumeration and an ensemble of two learned win-probability
models. Team MakeNoMistakes won the IITB × Hyde AI Builder Hackathon (17 October 2026) with it.

The agent looks one move ahead. For every legal move it computes the expected probability of
winning from the position that move leads to, and plays the best one. All of the work is in making
that probability estimate good and fast.

## The task

- Two-player Catan on [catanatron](https://github.com/bcollazo/catanatron) (a version pinned and
  patched by the organisers), first to 10 victory points, no trades between players. Bank and port
  trades are allowed.
- Opponents:
  - **F**: catanatron's `ValueFunctionPlayer`, a 1-ply search over 13 hand-weighted features. Its code is public.
  - **O**: the organisers' trained bot. It was never visible to us.
- The only hidden information is the opponent's unplayed development cards. The agent receives a
  copy of the game with those cards redrawn at random.
- CPU cap per game: 300 ms plus 12.5 ms per decision, at most 1.5 s. A game that exceeds it is
  finished with random moves.
- Score: win rate against F and against O over 1,000 games each.

## Results

The final model is **v6** (`submissions/v6n-divyaansh`). On the public leaderboard it scored
**0.843 ± 0.022 against F and 0.728 ± 0.028 against O** (mean 0.785, 1st place), using **128 ms of
CPU per game**.

Every version below was played on the same 300 games of the organisers' scoring script
(`catan_kit.evaluate`, seed0 600000) against F, so the column is directly comparable (each value is
about ± 0.04 to 0.05).

| version (folder in `submissions/`) | main change | vs F, official script | leaderboard F / O | CPU ms/game |
|---|---|---|---|---|
| v0 (`v0-rulebot`) | rule bot (best of a study of popular human strategies) | 0.637 | | 47 * |
| v1 (`v1`) | logistic value fitted on 14,000 F-vs-F games, plus a hand-set discard penalty | 0.640 | | 70 * |
| v2 (`v2`) | + snake-draft opening lookahead with a learned configuration score | 0.763 | 0.763 / 0.559 | 95 |
| v3 (`v3`) | + feature-group weight scales chosen by a league "race" | 0.787 | | 99 |
| v4 (`v4`) | + opening score refitted on games where our own agent played the middle game | 0.783 | | 91 |
| v5 (`v5`) | self-play value (lvsb) + an F-only lookahead behind an F detector | 0.827 | 0.792 / 0.628 | 387 |
| **v6** (`v6n-divyaansh`) | **50/50 logit mix of lvsb and rr3; F-only lookahead removed** | **0.857** | **0.843 / 0.728** | 100.6 |
| v7 (`v7-divyaansh`) | v6 + opening score refitted with added games against v6 itself and the rule bot | 0.860 | | 98 |
| v8 (`v8-divyaansh`) | v7 + second opening refit + bounded endgame win search | 0.870 | | 119 |

\* measured on a laptop; the other CPU figures come from the organisers' scoring CPU (AMD EPYC 9R14).
The leaderboard charged v2, v5 and v6 97, 258 and 128 ms per game.

Other packages in `submissions/`:
- `v6-divyaansh`: v6's value with v5's F-only lookahead still on. It scored 0.843 on the official
  script against 0.857 for the uploaded v6, at 377 ms per game, so it was not uploaded.
- `v4_mnm_tuned`: a teammate's variant, with v1's agent and weights tuned by CEM on win rate
  against F. It scores 0.804 against F but 0.385 head to head against v6.
- `v9b-pranav`: teammate Pranav's variant, with v8's code and a four-model value blend. It is level
  with v8: 0.500 head to head over 2,400 games.

v7 and v8 were built after v6 and were not uploaded. v8 beats v6 0.5125 head to head over 2,400
games, a small edge, and v6 stayed the final submission.

### Held-out checks

These were run on boards and a dice key never used for any choice, with 800 games per row.

| | v5 (`v5`) | v6 | v8 (`v8-divyaansh`) |
|---|---|---|---|
| vs F, held-out set (seed0 7100000) | 0.831 | 0.8525 | 0.854 |
| vs F, second fresh set (seed0 9900000) | | 0.855 | 0.866 |
| head to head vs the v5 package | | 0.596 | 0.6325 |
| vs the rule bot | 0.674 | 0.7275 | 0.7425 |

## How it works

`mnm/agent/agent.py` makes each decision in five steps:

1. **Observation.** It reads the harness's masked copy of the game.
2. **Move generation.** It lists every legal move.
3. **Exact outcomes.** A random result is enumerated, not sampled:
   - a robber steal is weighted by the victim's hand, which is known exactly (19 cards of each
     resource, minus the bank, minus ours);
   - a development-card buy is weighted by the cards still unseen.
4. **Value.** Each successor position is mapped to 83 hand-made features: production per resource
   after the robber, reachable and open settlement spots, hand and affordability, development
   cards, army and road status, ports, whose move it is, expected cards lost to a 7, and the
   opponent's expected hidden victory points. A linear model turns these into P(win). A position
   where we have already won scores 1.
5. **Move.** It plays the move with the highest expected value.

On top of these steps:
- a knight is scored with its best robber placement;
- Road Building is scored with its two greedy free roads;
- before rolling, the agent plays a knight only if the robber blocks its own production.

`mnm_core.py` holds the fast primitives, so a whole game costs about 100 ms:
- a hand-written state copy (7 µs, against 43 µs for the engine's);
- exact chance enumeration;
- F's value re-implemented, equal to the engine's on 3,595 positions and 4× faster.

**The value ensemble (v6).** v6 adds the logits of two linear fits with weight 0.5 each. Averaging
two linear models gives another linear model, so this costs nothing at run time
(`mnm/tools/merge_mix.py` folds the two into `mnm_value_mix1.json`).

- **lvsb**: logistic regression on positions from 5,000 games of our agent playing itself, each
  labelled by the final winner.
- **rr3**: logistic regression on 8,400 games of a league of seven bots, then refitted with a
  pairwise ranking loss on 29,000 successor positions, each labelled by three Monte Carlo rollouts.

The reason for the mix: a 1-ply argmax picks whatever move its value overrates. An outcome-fitted
value orders two candidate moves the same way as rollouts only 56.5% of the time. Two models
trained on different data with different losses make different errors, and averaging removes part
of what the argmax would exploit.

| value (same agent and opening, fresh seeds) | head to head vs v5's value | vs F (exact copy of F) |
|---|---|---|
| lvsb alone (v5's value) | 0.500 by definition | 0.770 |
| rr3 alone | 0.5275 (800 games) | 0.825 |
| 0.5 lvsb + 0.5 rr3 (v6) | **0.579** (1,600 games) | **0.843** |

**Hand-set discard term.** The outcome fit gives expected discards almost no weight, because F's
outcomes barely depend on them. Our agent then ended turns on 8 or more cards and lost 13 cards a
game to 7s. A hand-set penalty of 0.15 logit per expected lost card took v1 from 0.59 to 0.68
against F.

**Opening.** For the four initial settlements, `mnm_open.py` simulates the rest of the snake draft
on a light board model, with the opponent playing F's greedy pick. It scores each finished draft
with an asymmetric logistic model over 18 opening features: production by resource,
complementarity, ports, number spread and expansion room. The model is fitted on game results.
Refitting that score on games played by our own middle game, instead of F's, added 6 points.

## Evaluation protocol

- A change was judged only by play, never by fit quality.
- Paired games: the same boards and dice for both variants, each board played from both seats.
- Two seed sets of 400 games: one set alone can mislead by 5 to 8 points.
- Head to head against the current champion, used as the proxy for the unseen O. From v5 to v6
  this proxy gained about 8 points and the leaderboard score against O gained 10.
- Before an upload: the official scoring script, an 800-game held-out set with a dice key never
  used for any choice, and gates of 0 errors and 0 games over the clock.

**Robustness check** (`docs/ZOO_REPORT-divyaansh.md`). v6 and v8 played 27 opponents (10,000
games each, fresh boards), many built unlike our agents:
- catanatron's random and victory-point players;
- alpha-beta and Monte Carlo tree search with unlimited thinking time;
- F with other weights or random noise;
- our teammates' and forks' bots;
- our earlier versions.

Results:
- Over the 25 opponents that are not near-mirrors, v6 averages 0.815, with 0.688 over its worse
  half; v8 averages 0.825 and 0.710.
- v6 wins every matchup, including 0.865 against depth-2 alpha-beta search, which itself beats F 57%.
- For contrast, a bot whose weights were tuned directly on win rate against F scores 0.804 against
  F but only 0.385 against v6.

## What did not work

| idea | result |
|---|---|
| MLP value (better validation log-loss, 0.4425 vs 0.464) | 0.345 vs F: the argmax exploits its errors |
| Phase-interaction value (better log-loss) | 0.660 vs F, against 0.738 for the linear value on the same games |
| Deeper own-turn search with the learned value | 4 to 7 points worse (maximisation bias) |
| Values refitted on v6's own self-play and rollouts | 0.33 to 0.36 head to head against v6 |
| Weight-scale evolution (three races) | about +3 vs F, then a plateau; the last winner lost 0.44 to its base |
| F-only lookahead on top of v6's value | +0.4 points vs F for four times the CPU, so it was removed |

## Repository layout

```
catan_kit/        the organisers' harness and scoring script (GPL-3.0, unchanged)
examples/         the organisers' example agents, including F (f_agent.py)
mnm/agent/        the agent (agent.py), features and fast primitives (mnm_core.py),
                  opening (mnm_open.py), F detector (mnm_oppid.py), value and opening weights (*.json)
mnm/tools/        arena.py (harness-rules arena with paired seeds), arena_free.py, tournament.py,
                  gen_data.py, train.py, roll.py + train_roll.py (ranking fits), merge_mix.py,
                  build_submission.py, summarize.py, trace.py, race.py
mnm/jobs/         every experiment as a shell script (paths assume the hackathon team machine)
mnm/bots/         fork bots used as opponents and for experiments (fastf, hbot, mbot, obot, sbot,
                  vbot) and zoo-divyaansh (catanatron's own players behind the agent interface)
submissions/      every package: v0-rulebot, v1 to v5, v6-divyaansh, v6n-divyaansh (final,
                  uploaded), v7-divyaansh, v8-divyaansh, and the teammate variants v4_mnm_tuned, v9b-pranav
docs/             RESULTS.md (every experiment with numbers), ROADMAP.md (decisions and method),
                  ZOO_REPORT-divyaansh.md (robustness study), report.pdf (4-page report),
                  slides.pdf (6-slide presentation)
```

## How to run

**Original hackathon kit: https://github.com/lyric-hyde/catan-hackathon-agent**

Everything except catanatron is in this repository, including the organisers' harness
(`catan_kit/`, GPL-3.0, see below). `requirements.txt` installs catanatron 3.3.0 from its GitHub
repository at the commit the hackathon pinned, plus numpy, scipy, scikit-learn, networkx and
psutil. Python 3.11 is required.

Tested from a fresh clone in a new virtualenv on Linux:

```bash
git clone https://github.com/divyaanshNarkhede/catan-agent-makenomistakes.git
cd catan-agent-makenomistakes
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# check the install (determinism patch, engine version, example agents)
python -m catan_kit.selfcheck

# the organisers' scoring script: final model (v6) against F
python -m catan_kit.evaluate --a submissions/v6n-divyaansh/agent.py --b examples/f_agent.py --games 300 --seed0 600000

# our arena: paired seeds, harness clock, per-game logs (v6's value against our exact copy of F)
mkdir -p mnm/runs
python -m mnm.tools.arena --a mnm/agent/agent.py --a-params '{"weights": "mnm_value_mix1.json"}' \
    --b mnm/bots/fastf/agent.py --games 400 --workers 8 --log mnm/runs/example.jsonl
```

Any folder in `submissions/` can replace `v6n-divyaansh` in the scoring command. The scripts in
`mnm/jobs/` were written for the hackathon team machine (`cd ~/catan-agent-hackathon`). Run them
from this repository's root instead.

A submission package is a self-contained folder: `agent.py` with `class Agent:
decide(obs, playable_actions) -> int`, its helper modules, weights and an optional `mnm_config.json`.

## Team and credits

Team MakeNoMistakes, IIT Bombay.

Built on [catanatron](https://github.com/bcollazo/catanatron) by Bryan Collazo (GPL-3.0), which
is installed by `requirements.txt` and not included. `catan_kit/` and `examples/` are the
organisers' hackathon kit ([lyric-hyde/catan-hackathon-agent](https://github.com/lyric-hyde/catan-hackathon-agent)),
included unchanged under its GPL-3.0 license (`catan_kit/LICENSE`, `catan_kit/NOTICE.md`).
