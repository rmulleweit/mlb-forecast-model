# MLB Forecast Project - Daily forecasts
# Pulls today's schedule and probable starters from the MLB Stats API
# and gives a win probability for every game.
#
# Run:  python3 step4_predict_today.py               (today)
#       python3 step4_predict_today.py 2027-04-01    (any date)
#
# During the season, refresh the model each morning first:
#   python3 step1_get_data.py 2027
#   python3 step3_build_model.py
#   python3 step4_predict_today.py

import json
import math
import os
import sys
from collections import defaultdict
from datetime import date

import requests

from step2_features import TEAM_RENAMES, LeagueState, to_date

API = "https://statsapi.mlb.com/api/v1"


# ---------- Load the saved model ----------
with open("results/model_state.json") as f:
    saved = json.load(f)

s = saved["settings"]
state = LeagueState(s["k"], s["carryover"], s["pitcher_carryover"], s["prior_ip"])
state.season = saved["season"]
state.elo.update(saved["elo"])
for pid, stats in saved["pitchers"].items():
    state.pitchers[int(pid)] = stats
state.league = saved["league"]
state.last_game = {t: to_date(d) for t, d in saved["last_game"].items()}
state.bullpen = defaultdict(list, {t: [(to_date(d), o) for d, o in v] for t, v in saved["bullpen"].items()})
state.wins.update(saved["wins"])
state.losses.update(saved["losses"])

features = saved["model"]["features"]
intercept = saved["model"]["intercept"]
coefs = dict(zip(features, saved["model"]["coefficients"]))


# ---------- Today's games ----------
day = sys.argv[1] if len(sys.argv) > 1 else date.today().isoformat()
day_obj = to_date(day)

# A new season: carry ratings over the same way the model was trained
if day_obj.year > state.season:
    state.new_season(day_obj.year)

params = {"sportId": 1, "date": day, "gameType": "R", "hydrate": "probablePitcher"}
schedule = requests.get(f"{API}/schedule", params=params, timeout=60).json()
games = [g for d in schedule.get("dates", []) for g in d["games"]]
if not games:
    print(f"No regular-season MLB games on {day}.")
    sys.exit()


def win_prob(f):
    score = intercept + sum(coefs[name] * f[name] for name in features)
    return 1 / (1 + math.exp(-score))


def fip_text(pid):
    return f"{state.pitcher_fip(pid) + 3.10:.2f}" if pid else "  ? "


rows = []
for g in games:
    home = TEAM_RENAMES.get(g["teams"]["home"]["team"]["name"], g["teams"]["home"]["team"]["name"])
    away = TEAM_RENAMES.get(g["teams"]["away"]["team"]["name"], g["teams"]["away"]["team"]["name"])
    hp = g["teams"]["home"].get("probablePitcher", {})
    ap = g["teams"]["away"].get("probablePitcher", {})
    f = state.features(home, away, hp.get("id"), ap.get("id"), day_obj)
    p = win_prob(f)
    rows.append({
        "date": day,
        "away_team": away,
        "home_team": home,
        "away_pitcher": ap.get("fullName", "TBD"),
        "home_pitcher": hp.get("fullName", "TBD"),
        "away_elo": round(state.elo[away]),
        "home_elo": round(state.elo[home]),
        "away_pitcher_fip": fip_text(ap.get("id")),
        "home_pitcher_fip": fip_text(hp.get("id")),
        "home_win_prob": round(p, 3),
        "pick": home if p >= 0.5 else away,
    })


# ---------- Print and save ----------
print(f"\nMLB FORECASTS FOR {day}\n")
for r in rows:
    p = r["home_win_prob"]
    print(f"{r['away_team']:<22} {(1 - p) * 100:5.1f}%   @   {r['home_team']:<22} {p * 100:5.1f}%")
    print(f"   Starters: {r['away_pitcher']} (FIP {r['away_pitcher_fip']}) vs {r['home_pitcher']} (FIP {r['home_pitcher_fip']})")
    print(f"   Elo: {r['away_elo']} vs {r['home_elo']}   Pick: {r['pick']}\n")

os.makedirs("results/forecasts", exist_ok=True)
path = f"results/forecasts/{day}.csv"
with open(path, "w") as f:
    f.write(",".join(rows[0].keys()) + "\n")
    for r in rows:
        f.write(",".join(f'"{v}"' if isinstance(v, str) and "," in v else str(v) for v in r.values()) + "\n")
print(f"Saved {path}  (missing starters show as TBD and are treated as league average)")
