# MLB Forecast Project - Elo Model (2026 season)
# Predicts every game using only information known BEFORE that game,
# then grades the predictions against what actually happened.

import math

import pandas as pd
import matplotlib.pyplot as plt

games = pd.read_csv("games_2026.csv")
games["home_win"] = games["home_score"] > games["away_score"]
print(f"Games: {len(games):,}")

START_RATING = 1500   # every team starts here
HOME_EDGE = 24        # Elo points added to the home team (about a 53.5% win chance between equal teams)


# ---- Elo win probability ----
def win_probability(home_rating, away_rating):
    """Chance the home team wins, from the rating gap."""
    gap = (home_rating + HOME_EDGE) - away_rating
    return 1 / (1 + 10 ** (-gap / 400))


# ---- Run the whole season with one K value ----
# K controls how much one game moves a rating. Big K reacts fast, small K is steady.
def run_elo(k):
    ratings = {}
    probs = []
    history = []

    for game in games.itertuples():
        home_r = ratings.get(game.home_team, START_RATING)
        away_r = ratings.get(game.away_team, START_RATING)

        # 1. Predict BEFORE the game
        p_home = win_probability(home_r, away_r)
        probs.append(p_home)

        # 2. Then update ratings with the real result
        result = 1 if game.home_win else 0
        change = k * (result - p_home)
        ratings[game.home_team] = home_r + change
        ratings[game.away_team] = away_r - change

        history.append({"date": game.date, "team": game.home_team, "rating": ratings[game.home_team]})
        history.append({"date": game.date, "team": game.away_team, "rating": ratings[game.away_team]})

    return probs, ratings, pd.DataFrame(history)


# ---- Grading ----
def grade(prob_home, actual):
    """Accuracy, Brier score, and log loss. Lower Brier and log loss are better."""
    prob_home = pd.Series(prob_home, index=actual.index)
    picked_home = prob_home >= 0.5
    accuracy = (picked_home == actual).mean() * 100
    brier = ((prob_home - actual.astype(int)) ** 2).mean()
    logloss = -(actual * prob_home.apply(math.log) + (~actual) * (1 - prob_home).apply(math.log)).mean()
    return accuracy, brier, logloss


# ---- Baselines (all use only past information) ----
wins, losses, home_pct, away_pct = {}, {}, [], []
for game in games.itertuples():
    for team, store in ((game.home_team, home_pct), (game.away_team, away_pct)):
        w, l = wins.get(team, 0), losses.get(team, 0)
        store.append(w / (w + l) if w + l else 0.5)
    winner, loser = (game.home_team, game.away_team) if game.home_win else (game.away_team, game.home_team)
    wins[winner] = wins.get(winner, 0) + 1
    losses[loser] = losses.get(loser, 0) + 1

games["home_pct_before"] = home_pct
games["away_pct_before"] = away_pct

baselines = {
    # Always pick home, with a flat 53% chance (the long-run MLB home win rate)
    "Always pick home team": pd.Series(0.53, index=games.index),
    # Pick the better record so far (home if tied), with a mild 55% confidence
    "Pick better record": (games["home_pct_before"] >= games["away_pct_before"]).map({True: 0.55, False: 0.45}),
}


# ---- Try several K values ----
print("\nCHOOSING K (how fast ratings move)")
print(f"{'K':>4} {'Accuracy':>9} {'Brier':>7} {'LogLoss':>8}")
for k in [2, 4, 6, 8, 10, 12]:
    probs, _, _ = run_elo(k)
    acc, brier, ll = grade(probs, games["home_win"])
    print(f"{k:>4} {acc:>8.1f}% {brier:>7.4f} {ll:>8.4f}")

K = 6
probs, ratings, history = run_elo(K)
games["elo_prob_home"] = probs
print(f"\nUsing K = {K}")


# ---- Results: whole season and after April (once ratings have settled) ----
def report(mask, label):
    print(f"\n{label}  ({mask.sum():,} games)")
    print(f"{'Model':<24} {'Accuracy':>9} {'Brier':>7} {'LogLoss':>8}")
    for name, p in list(baselines.items()) + [("Elo model", games["elo_prob_home"])]:
        acc, brier, ll = grade(p[mask], games.loc[mask, "home_win"])
        print(f"{name:<24} {acc:>8.1f}% {brier:>7.4f} {ll:>8.4f}")
    print(f"{'(Coin flip)':<24} {50.0:>8.1f}% {0.25:>7.4f} {math.log(2):>8.4f}")

report(games["date"] >= "2026-01-01", "WHOLE SEASON")
report(games["date"] >= "2026-05-01", "MAY TO END OF SEASON")


# ---- Calibration: when the model says 60%, does the team win about 60%? ----
fav_prob = games["elo_prob_home"].where(games["elo_prob_home"] >= 0.5, 1 - games["elo_prob_home"])
fav_won = (games["elo_prob_home"] >= 0.5) == games["home_win"]
buckets = pd.cut(fav_prob, [0.5, 0.55, 0.6, 0.65, 0.7, 1.0], right=False)
calibration = pd.DataFrame({"games": fav_won.groupby(buckets, observed=True).size(),
                            "predicted": fav_prob.groupby(buckets, observed=True).mean() * 100,
                            "actual": fav_won.groupby(buckets, observed=True).mean() * 100}).round(1)
print("\nCALIBRATION (favorite's predicted vs actual win %)")
print(calibration)


# ---- Final Elo rankings ----
final = pd.Series(ratings).sort_values(ascending=False).round(0).astype(int)
print("\nFINAL ELO RATINGS")
print(final.to_string())


# ---- Biggest upsets ----
games["winner_prob"] = games["elo_prob_home"].where(games["home_win"], 1 - games["elo_prob_home"])
upsets = games.nsmallest(5, "winner_prob")
print("\nBIGGEST UPSETS (lowest win chance for the team that won)")
for g in upsets.itertuples():
    winner = g.home_team if g.home_win else g.away_team
    print(f"  {g.date}  {g.away_team} {g.away_score} @ {g.home_team} {g.home_score}  "
          f"-> {winner} had a {g.winner_prob * 100:.1f}% chance")


# ---- Save ----
games.to_csv("elo_predictions_2026.csv", index=False)

# Chart 1: calibration
plt.figure(figsize=(6, 6))
plt.plot([50, 75], [50, 75], "--", color="gray", label="Perfect")
plt.plot(calibration["predicted"], calibration["actual"], "o-", label="Elo model")
plt.xlabel("Predicted win % for favorite")
plt.ylabel("Actual win %")
plt.title("Elo Model Calibration, 2026")
plt.legend()
plt.tight_layout()
plt.savefig("calibration.png")

# Chart 2: rating over the season for the top and bottom 3 teams
plt.figure(figsize=(10, 6))
for team in list(final.index[:3]) + list(final.index[-3:]):
    team_hist = history[history["team"] == team].groupby("date")["rating"].last()
    plt.plot(pd.to_datetime(team_hist.index), team_hist.values, label=team)
plt.axhline(1500, color="gray", linewidth=0.8)
plt.ylabel("Elo rating")
plt.title("Elo Ratings Through the 2026 Season")
plt.legend()
plt.tight_layout()
plt.savefig("elo_ratings.png")
print("\nSaved elo_predictions_2026.csv, calibration.png, elo_ratings.png")
