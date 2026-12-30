# Swing or take

For every pitch, how many runs is it worth to swing, and how many to take? This project models both from Statcast data and turns the answer into an interactive site: a quiz for players and coaches, a strike zone heat map for any hitter, count and pitch type, and a ranking of hitters by decision quality.

> The site files in this repository are **simulated** until `python run.py build` has been run on real data. The site says which one it is showing.

[中文說明](README.zh.md)

![Quiz screen after an answer, with the heat map and run values](docs/quiz.png)

*Quiz mode. Orange means swing, blue means take. Simulated data.*

## Why the count matters

The same hitter, pitcher and fastball at 3-0 (left) and 0-2 (right). With two strikes, taking a strike ends the at-bat, so the area worth swinging at grows.

![Heat maps at 3-0 and 0-2](docs/count.png)

## What the site does

- **Quiz**: ten pitches a round. Pick from the location, or react to a ball in flight. Scoring is in runs lost, so a bad miss costs more than a close one, and near-ties cost nothing.
- **Zone**: choose a hitter, count, pitch type and pitcher hand, then move the pitch to see both values.
- **Ranking**: runs lost per 100 pitches, split into swinging when he should have taken and the reverse.

## Method

- **Take** = P(called strike) × value of one more strike + P(ball) × value of one more ball
- **Swing** = P(whiff) × value of one more strike + P(foul) × value after a foul + P(in play) × expected xwOBA
- Both are measured against the average wOBA of the current count and converted to runs.
- Three XGBoost models supply the pieces: called strike, swing outcome (three classes) and xwOBA on balls in play. Inputs are location, count, velocity, movement, pitch type and handedness.
- **Hitter adjustments** use empirical Bayes shrinkage on cross-fitted residuals, `delta = S / (I + 1/τ²)`, so hitters with few pitches stay close to the league.
- **Validation** trains on earlier seasons and tests on the latest one. It reports log loss against baselines, calibration, and predicted against actual run value.

```mermaid
flowchart LR
  A[Statcast pitches] --> B[Features and count values]
  B --> C[League models<br/>XGBoost x3]
  C --> D[Hitter adjustments<br/>empirical Bayes]
  D --> E[Swing value vs take value]
  E --> F[Validation on latest season]
  E --> G[Static site]
```

## Results

**Check on simulated data.** The true answer is known there, so this tests the algorithm, not baseball.

| | Result |
|---|---|
| Same verdict as the truth, leaving out pitches within 0.015 runs | 99.4% |
| Mean error, league model only | 0.0136 runs |
| Mean error with hitter adjustments | 0.0102 runs |

**Real Statcast data.** Trained on 2024-2025, tested on 2026, which the model had not seen.

| | Baseline | League model | With hitter adjustments |
|---|---|---|---|
| Swing outcome, log loss | 1.0810 (count only) | 0.9632 | **0.9527** |
| xwOBA on balls in play, RMSE | 0.3813 (mean) | 0.3757 | **0.3739** |

- Called strike AUC is 0.989, with a calibration error of 1.4 percentage points.
- Whiff calibration error is 2.7 percentage points. These are first-version numbers, from before every season was put on one strike zone definition; they will be replaced after a refit.
- Predicted and actual run values differ by 0.0035 runs per pitch on average across groups.

## Run it

Python 3.11 or later. On Windows, activate with `.venv\Scripts\activate`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run.py demo
python run.py fetch
python run.py build
python -m http.server --directory web
```

`demo` checks the setup on simulated data, `fetch` downloads Statcast, and `build` trains, validates and rewrites the site files. Then open http://localhost:8000. On a Mac, if XGBoost cannot find `libomp`, run `brew install libomp`.

Tests: `python -m pytest`

## Code map

| File | What it does |
|---|---|
| `run.py` | Commands and the full pipeline |
| `swingdecision/data.py` | Cleaning, features, count values, the swing and take formulas |
| `swingdecision/models.py` | XGBoost models and cross-fitting |
| `swingdecision/hitters.py` | Empirical Bayes hitter adjustments |
| `swingdecision/validate.py` | Validation report and ranking |
| `swingdecision/simulate.py` | Simulated data with known truth |
| `swingdecision/export.py` | Packs the model for the browser |
| `web/` | The site: plain HTML and JavaScript, no build step |

## Limits

1. **Selection bias.** Swing outcomes are seen only when a hitter chose to swing, usually at pitches he read well. The value of swinging at pitches hitters normally take, mostly outside the zone, may be overstated.
2. **No base-out state yet.** Values are for an average situation.
3. **Count values are not purely causal.** Hitters who reach 3-0 tend to be better, and the pitchers wilder.
4. **The strike zone changed twice in this window.** Umpire grading tightened in 2025 and the ABS zone arrived in 2026. All seasons are converted to the 2026 height-based zone, and called strikes are learned from the latest season only.
5. **The heat map and quiz use average velocity and movement** for each pitch type. The ranking uses each pitch's own numbers.
6. **The quiz trains zone and count judgment.** The ball flight is simplified, and nothing here shows that it improves hitting in games.

## Data

Statcast data from [Baseball Savant](https://baseballsavant.mlb.com), downloaded with [pybaseball](https://github.com/jldbc/pybaseball). Raw data is not included. This project is not affiliated with MLB.
