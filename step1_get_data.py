# MLB Forecast Project - Download all data (2021-2026)
# 1. Every regular-season game: teams, final score, probable starting pitchers, innings
# 2. Game-by-game logs for every probable starting pitcher (innings, K, BB, HR...)
#
# Run once:  python3 step1_get_data.py          (all seasons, about 3-5 minutes)
# Update:    python3 step1_get_data.py 2027     (re-download only 2027 and add it to the files)

import os
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

SEASONS = [int(s) for s in sys.argv[1:]] or [2021, 2022, 2023, 2024, 2025, 2026]
API = "https://statsapi.mlb.com/api/v1"
GAMES_FILE = "data/games_2021_2026.csv"
LOGS_FILE = "data/pitcher_logs_2021_2026.csv"
os.makedirs("data", exist_ok=True)
updating = len(sys.argv) > 1 and os.path.exists(GAMES_FILE)


# ---- Step 1: Games ----
def get_season(season):
    params = {
        "sportId": 1,
        "season": season,
        "gameType": "R",
        "startDate": f"{season}-03-01",
        "endDate": f"{season}-11-30",
        "hydrate": "probablePitcher,linescore",
    }
    data = requests.get(f"{API}/schedule", params=params, timeout=120).json()

    rows = []
    for day in data["dates"]:
        for game in day["games"]:
            home, away = game["teams"]["home"], game["teams"]["away"]
            if game["status"]["abstractGameState"] != "Final":
                continue
            if "score" not in home or "score" not in away or home["score"] == away["score"]:
                continue
            rows.append({
                "game_id": game["gamePk"],
                "season": season,
                "date": game["officialDate"],
                "game_number": game.get("gameNumber", 1),
                "home_team": home["team"]["name"],
                "away_team": away["team"]["name"],
                "home_score": home["score"],
                "away_score": away["score"],
                "home_pitcher_id": home.get("probablePitcher", {}).get("id"),
                "away_pitcher_id": away.get("probablePitcher", {}).get("id"),
                "home_pitcher": home.get("probablePitcher", {}).get("fullName"),
                "away_pitcher": away.get("probablePitcher", {}).get("fullName"),
                "innings": len(game.get("linescore", {}).get("innings", [])) or None,
                "day_night": game.get("dayNight"),
            })
    print(f"  {season}: {len(rows):,} games")
    return rows


print("Downloading games...")
games = pd.DataFrame([row for season in SEASONS for row in get_season(season)])
if updating:
    # Keep the other seasons, replace only the ones just downloaded
    old_games = pd.read_csv(GAMES_FILE)
    old_ids = set(old_games.loc[old_games["season"].isin(SEASONS), "game_id"])
    old_games = old_games[~old_games["season"].isin(SEASONS)]
    pd.concat([old_games, games]).to_csv(GAMES_FILE, index=False)
else:
    games.to_csv(GAMES_FILE, index=False)


# ---- Step 2: Pitcher game logs ----
jobs = set()
for side in ["home_pitcher_id", "away_pitcher_id"]:
    for season, pid in games[["season", side]].dropna().itertuples(index=False):
        jobs.add((int(season), int(pid)))
jobs = sorted(jobs)


def get_log(job):
    season, pid = job
    url = f"{API}/people/{pid}/stats"
    params = {"stats": "gameLog", "group": "pitching", "season": season, "gameType": "R"}
    try:
        data = requests.get(url, params=params, timeout=60).json()
        splits = data["stats"][0]["splits"] if data.get("stats") else []
    except Exception:
        return []
    rows = []
    for s in splits:
        st = s["stat"]
        rows.append({
            "game_id": s["game"]["gamePk"],
            "pitcher_id": pid,
            "started": st.get("gamesStarted", 0),
            "outs": st.get("outs"),
            "earned_runs": st.get("earnedRuns"),
            "strikeouts": st.get("strikeOuts"),
            "walks": st.get("baseOnBalls"),
            "hit_by_pitch": st.get("hitByPitch"),
            "home_runs": st.get("homeRuns"),
            "batters_faced": st.get("battersFaced"),
            "pitches": st.get("numberOfPitches"),
        })
    return rows


print(f"\nDownloading game logs for {len(jobs):,} pitcher-seasons...")
with ThreadPoolExecutor(max_workers=8) as pool:
    results = list(pool.map(get_log, jobs))

logs = pd.DataFrame([row for result in results for row in result])
print(f"  {len(logs):,} pitcher appearances")
if updating:
    old_logs = pd.read_csv(LOGS_FILE)
    drop_ids = old_ids | set(games["game_id"])
    old_logs = old_logs[~old_logs["game_id"].isin(drop_ids)]
    logs = pd.concat([old_logs, logs])
logs.to_csv(LOGS_FILE, index=False)

print(f"\nSaved {GAMES_FILE} and {LOGS_FILE}")
