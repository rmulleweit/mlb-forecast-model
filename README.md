# MLB Game Forecast Model

An independent MLB forecasting project. The model gives a win probability for every game using only information available **before first pitch**, then grades each forecast against the final result. Hits and misses both stay on the record.

## 2026 Season Results

Tested on all **2,430 regular-season games** of the 2026 MLB season. Each prediction uses only games already played (no future data).

| Model | Winners picked | Brier score (lower is better) |
|---|---|---|
| Coin flip | 50.0% | 0.2500 |
| Always pick home team | 52.8% | 0.2492 |
| Pick team with better record | 54.0% | 0.2485 |
| **Elo model** | **55.3%** | **0.2467** |

The Elo model beats both baselines. The gain over the better-record baseline is modest (about 1.3 points), which is typical for baseball: it is the hardest major sport to predict, and even the best public models top out in the high 50s.

### Calibration

When the model says a team has a 57% chance, does that team win about 57% of the time?

| Favorite's predicted win % | Games | Actual win % |
|---|---|---|
| 52.5% | 1,446 | 53.1% |
| 56.9% | 765 | 57.5% |
| 61.7% | 185 | 60.0% |
| 66.7% | 34 | 70.6% |

![Calibration](calibration.png)

### Ratings through the season

![Elo ratings](elo_ratings.png)

Final top 3: Milwaukee Brewers (1580), Los Angeles Dodgers (1560), Tampa Bay Rays (1555).
Biggest upset: Athletics win 7-3 at Boston on August 8 with a 31% pregame chance.

## How the Model Works

1. Every team starts the season at a rating of 1500.
2. Before each game, the rating gap is turned into a win probability. The home team gets a 24-point boost (about a 53.5% edge between equal teams).
3. After the game, the winner takes rating points from the loser. Upsets move ratings more than expected results.
4. K (how fast ratings move) was tested from 2 to 12; K = 6 performed best.

## Limitations

- **K was chosen using 2026 data**, so the 55.3% is slightly optimistic. Next version: choose K on 2021–2025 and test on 2026.
- **All teams start at 1500**, so early-season forecasts know nothing about team quality. Carrying over last season's ratings should help.
- **No starting pitchers yet**, which are the biggest single-game factor in baseball.

## Roadmap

- [x] Collect 2026 game results
- [x] Home-team and better-record baselines
- [x] Elo model with calibration check
- [ ] Add 2021–2025 seasons for a true out-of-sample test
- [ ] Starting pitcher adjustment
- [ ] Bullpen fatigue and rest days
- [ ] Daily forecasts for the 2027 season

## Files

| File | What it is |
|---|---|
| `elo_model.py` | Runs the Elo model, baselines, calibration, and charts |
| `games_2026.csv` | Every 2026 regular-season game: date, teams, final score |
| `elo_predictions_2026.csv` | The model's pregame win probability for every game |
| `step1_get_games.py` | Downloads games for multiple seasons from the MLB Stats API |

## How to Run

```
pip install -r requirements.txt
python elo_model.py
```

## Data

Game results from the public MLB Stats API. This is a noncommercial research project; forecasts are for analysis, not betting advice.
