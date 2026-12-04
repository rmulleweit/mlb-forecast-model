# MLB Game Forecast Model

## About This Project

This project predicts who will win Major League Baseball games before they start. For every game, the model looks at two things: how strong each team has been playing, using a rating that goes up when a team wins and down when it loses, and how good each team's starting pitcher has been in his recent starts, based on strikeouts, walks and home runs allowed. It combines those into a win probability, like "Phillies 56%, Rays 44%." I built it in Python using six seasons of real MLB data (2021–2026). I trained it on 2021–2025, then tested it on the 2026 season, which it had never seen. It picked the winner in 56.2% of 2,430 games, beating simple strategies like always picking the home team (52.8%) or picking the team with the better record (54.0%). That may sound low, but baseball is the hardest major sport to predict, and even the best models land in the high 50s. I also tested ideas that didn't work, like rest days and bullpen fatigue, and I documented them rather than hiding them. The model can now make daily predictions for the 2027 season.

## 2026 Season Results (out-of-sample)

The model was **tuned on 2022–2025 and tested once on 2026**, a season it never saw. Every prediction uses only games already played.

![Model vs baselines](results/model_comparison.png)

| Model | Winners picked | Brier score (lower is better) | Log loss |
|---|---|---|---|
| Coin flip | 50.0% | 0.2500 | 0.6931 |
| Always pick home team | 52.8% | 0.2492 | 0.6915 |
| Pick team with better record | 54.0% | 0.2485 | 0.6902 |
| Version 1: Elo, reset to 1500 each season | 55.3% | 0.2467 | 0.6865 |
| Elo with season carryover + margin of victory | 55.9% | 0.2454 | 0.6838 |
| **Full model: Elo + starting pitchers** | **56.2%** | **0.2449** | **0.6827** |

Tested on **2,430 games** (2026), tuned on **9,734 games** (2022–2025), with 2021 as a warm-up season.

The gains are small in percentage points, which is normal for baseball: it is the hardest major sport to predict, and even the best public models top out in the high 50s. The Brier score and log loss show the probabilities themselves improving at every step.

### Calibration

When the model says a team has a 62% chance, does it win about 62% of the time?

| Favorite's predicted win % | Games | Actual win % |
|---|---|---|
| 52.5% | 1,166 | 54.3% |
| 57.3% | 787 | 53.4% |
| 61.9% | 356 | 65.2% |
| 66.6% | 102 | 66.7% |
| 72.3% | 19 | 68.4% |

![Calibration](results/calibration_v2.png)

## How the Model Works

The model combines two pregame signals in a logistic regression:

**1. Team strength (Elo rating)**
- Every team has a rating that rises with wins and falls with losses, weighted by how surprising the result was and the margin of victory.
- Between seasons, each team keeps 70% of its distance from average, so April forecasts are not starting from zero.
- 100 Elo points of advantage is worth roughly **10 percentage points** of win probability.

**2. Starting pitcher quality (FIP-style rating)**
- Built from each starter's strikeouts, walks, hit batters and home runs allowed in **previous starts only** (FIP measures the outcomes a pitcher controls most).
- Small samples are blended toward league average (60 innings of "average" added), and last season's stats count at 70%.
- A 1-run edge in starter FIP is worth roughly **5 percentage points** of win probability.

**Home field** adds about 3 percentage points.

Best-rated starters at the end of 2026: Chris Sale (2.71), Tarik Skubal (2.75), Jacob Misiorowski (2.82), Cristopher Sánchez (2.98), Paul Skenes (3.00).

## What Didn't Work

Features were kept only if removing them made the **2025 validation season** noticeably worse (log loss change of at least 0.0005), so the 2026 test stayed untouched.

| Idea tested | Effect on 2025 log loss when removed | Decision |
|---|---|---|
| Elo rating | +0.0081 (big loss without it) | Kept |
| Starting pitcher rating | +0.0014 | Kept |
| Rest days (days off before the game) | −0.0006 (model was *better* without it) | Dropped |
| Bullpen fatigue (relief outs in the last 3 days) | +0.0001, with the wrong sign | Dropped |

Rest and bullpen workload sound important, but at the game level they added noise, not signal. One likely reason: the bullpen measure is an estimate (team outs minus starter outs), not actual reliever usage.

## Roadmap

- [x] Collect 2026 game results
- [x] Home-team and better-record baselines
- [x] Elo model with calibration check
- [x] Add 2021–2025 seasons for a true out-of-sample test
- [x] Starting pitcher adjustment
- [x] Bullpen fatigue and rest days (tested, not kept; see above)
- [x] Daily forecasts for the 2027 season
- [ ] Lineups and platoon splits (batter vs. pitcher handedness)
- [ ] Park factors
- [ ] Publish daily forecasts and a running 2027 record

## Daily Forecasts (2027)

```
python3 step1_get_data.py 2027     # add the latest 2027 results (about 1 minute)
python3 step3_build_model.py       # update ratings
python3 step4_predict_today.py     # today's forecasts
```

Example output:
```
Tampa Bay Rays          43.7%   @   Philadelphia Phillies   56.3%
   Starters: Nick Martinez (FIP 4.05) vs Zack Wheeler (FIP 3.23)
   Elo: 1533 vs 1523   Pick: Philadelphia Phillies
```
Forecasts are saved to `results/forecasts/YYYY-MM-DD.csv`. Use `python3 step4_predict_today.py 2027-04-01` for any date.

## How to Run

Run the steps in order from the main folder:

```
pip3 install -r requirements.txt
python3 step1_get_data.py          # download 2021-2026 (3-5 minutes, only needed once)
python3 step3_build_model.py       # tune, train, and test (about 1 minute)
python3 step4_predict_today.py     # forecasts for today (or add a date)
```

`step2_features.py` doesn't need to be run on its own. `step3` and `step4` use it automatically.

## Files

| Step | File | What it does |
|---|---|---|
| 1 | `step1_get_data.py` | Downloads games, probable starters, and pitcher game logs from the MLB Stats API |
| 2 | `step2_features.py` | Pregame features: Elo, pitcher ratings, rest, bullpen (all leak-free) |
| 3 | `step3_build_model.py` | Tunes, selects features, trains on 2022–2025, tests on 2026, saves charts |
| 4 | `step4_predict_today.py` | Forecasts for any date using the saved model |
| | `data/` | 14,601 games and 52,226 pitcher appearances, 2021–2026 |
| | `results/` | Charts, the 2026 predictions for every game, the results tables, and the saved model (`model_state.json`) |
| | `version1/` | The first version: Elo only, tested on 2026 (run `elo_model.py` from inside this folder) |

## Data

Game results, probable pitchers, and pitcher game logs from the public MLB Stats API. This is a noncommercial research project; forecasts are for analysis, not betting advice.
