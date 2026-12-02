# MLB Forecast Project - Step 1 and 2
# Step 1: Download every regular-season MLB game from 2021 to 2026 (scores + probable starting pitchers)
# Step 2: Calculate the baselines your model has to beat

import os

import pandas as pd
import requests

SEASONS = [2021, 2022, 2023, 2024, 2025, 2026]
DATA_FOLDER = "data"
GAMES_FILE = f"{DATA_FOLDER}/games.csv"


# ---- Step 1: Download one season of games from the free MLB Stats API ----
def download_season(season):
    print(f"Downloading {season}...")
    url = "https://statsapi.mlb.com/api/v1/schedule"
    params = {
        "sportId": 1,                      # 1 = MLB
        "season": season,
        "gameType": "R",                   # R = regular season
        "hydrate": "probablePitcher",      # include each team's announced starting pitcher
    }
    response = requests.get(url, params=params, timeout=60)
    response.raise_for_status()
    schedule = response.json()

    rows = []
    for day in schedule["dates"]:
        for game in day["games"]:
            # Skip games that were postponed, suspended, or not finished
            if game["status"]["abstractGameState"] != "Final":
                continue

            home = game["teams"]["home"]
            away = game["teams"]["away"]
            if "score" not in home or "score" not in away:
                continue

            rows.append({
                "game_id": game["gamePk"],
                "season": season,
                "date": game["officialDate"],
                "game_number": game.get("gameNumber", 1),   # 2 = second game of a doubleheader
                "home_team": home["team"]["name"],
                "away_team": away["team"]["name"],
                "home_score": home["score"],
                "away_score": away["score"],
                # Probable pitchers are announced before the game, so the model is allowed to use them
                "home_pitcher": home.get("probablePitcher", {}).get("fullName"),
                "home_pitcher_id": home.get("probablePitcher", {}).get("id"),
                "away_pitcher": away.get("probablePitcher", {}).get("fullName"),
                "away_pitcher_id": away.get("probablePitcher", {}).get("id"),
            })

    print(f"  {len(rows):,} games")
    return pd.DataFrame(rows)


os.makedirs(DATA_FOLDER, exist_ok=True)

# Only download if we have not already saved the games
if os.path.exists(GAMES_FILE):
    games = pd.read_csv(GAMES_FILE)
else:
    games = pd.concat([download_season(s) for s in SEASONS], ignore_index=True)
    games = games.drop_duplicates(subset="game_id", keep="last")
    games = games.sort_values(["date", "game_number", "game_id"]).reset_index(drop=True)
    games.to_csv(GAMES_FILE, index=False)

games["home_win"] = games["home_score"] > games["away_score"]
print(f"\nTotal games: {len(games):,}")


# ---- Step 2a: Each team's record BEFORE every game ----
# We walk through the games in date order and only count games already played.
# This prevents "leakage": using information from the future that wasn't known before the game.
wins = {}
losses = {}
home_pct_before = []
away_pct_before = []

for _, game in games.iterrows():
    # Reset records at the start of each season
    home_key = (game["season"], game["home_team"])
    away_key = (game["season"], game["away_team"])

    home_w, home_l = wins.get(home_key, 0), losses.get(home_key, 0)
    away_w, away_l = wins.get(away_key, 0), losses.get(away_key, 0)

    # Win percentage before this game (0.5 if the team hasn't played yet)
    home_pct_before.append(home_w / (home_w + home_l) if home_w + home_l > 0 else 0.5)
    away_pct_before.append(away_w / (away_w + away_l) if away_w + away_l > 0 else 0.5)

    # Now update the records with this game's result
    if game["home_win"]:
        wins[home_key] = home_w + 1
        losses[away_key] = away_l + 1
    else:
        wins[away_key] = away_w + 1
        losses[home_key] = home_l + 1

games["home_pct_before"] = home_pct_before
games["away_pct_before"] = away_pct_before


# ---- Step 2b: Baselines ----
# Baseline 1: always pick the home team
games["pick_home"] = True

# Baseline 2: pick the team with the better record so far (home team if tied)
games["pick_better_record"] = games["home_pct_before"] >= games["away_pct_before"]

games["home_correct"] = games["pick_home"] == games["home_win"]
games["record_correct"] = games["pick_better_record"] == games["home_win"]

print("\nBASELINES TO BEAT (% of winners picked correctly)")
print(f"  Always pick home team:     {games['home_correct'].mean() * 100:.1f}%")
print(f"  Pick better record:        {games['record_correct'].mean() * 100:.1f}%")

by_season = games.groupby("season").agg(
    games=("game_id", "count"),
    home_team_pct=("home_correct", "mean"),
    better_record_pct=("record_correct", "mean"),
)
by_season[["home_team_pct", "better_record_pct"]] *= 100
print("\nBY SEASON")
print(by_season.round(1))

# How often do we know both starting pitchers? (needed for the model later)
both_known = games["home_pitcher"].notna() & games["away_pitcher"].notna()
print(f"\nGames with both probable pitchers listed: {both_known.mean() * 100:.1f}%")

games.to_csv(f"{DATA_FOLDER}/games_with_baselines.csv", index=False)
print(f"\nSaved {DATA_FOLDER}/games_with_baselines.csv")
