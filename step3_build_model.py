# MLB Forecast Project - Build and test the full model
#
# 1. Walk through 2021-2026 one day at a time, recording each game's pregame features
# 2. Tune settings using 2022-2024 (train) and 2025 (validation)
# 3. Train the final model on 2022-2025
# 4. Test ONCE on 2026, a season the model never saw
#
# Run:  python3 step3_build_model.py

import json
import math
import os
from itertools import product

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from step2_features import TEAM_RENAMES, LeagueState, to_date

CANDIDATES = ["elo_diff", "sp_diff", "rest_diff", "bullpen_diff"]   # every feature we test


# ---------- Load data ----------
games = pd.read_csv("data/games_2021_2026.csv")
logs = pd.read_csv("data/pitcher_logs_2021_2026.csv")

for col in ["home_team", "away_team"]:
    games[col] = games[col].replace(TEAM_RENAMES)
games = games.sort_values(["date", "game_number", "game_id"]).reset_index(drop=True)
games["date_obj"] = games["date"].map(to_date)
games["home_win"] = (games["home_score"] > games["away_score"]).astype(int)

# Starting pitcher logs, looked up by (game, pitcher)
starts = logs[logs["started"] == 1].set_index(["game_id", "pitcher_id"])
start_lookup = {key: row for key, row in zip(starts.index, starts.to_dict("records"))}
for (game_id, pitcher_id), row in start_lookup.items():
    row["pitcher_id"] = pitcher_id


def starter_log(game_id, pitcher_id):
    if pitcher_id != pitcher_id:   # missing (NaN)
        return None
    return start_lookup.get((game_id, int(pitcher_id)))


# ---------- Walk through every season ----------
def run_history(k, carryover, pitcher_carryover, prior_ip):
    """Return a table of pregame features for every game, plus the final state."""
    state = LeagueState(k, carryover, pitcher_carryover, prior_ip)
    rows = []
    for (season, day), todays in games.groupby(["season", "date"], sort=True):
        if state.season != season:
            state.new_season(season)
        day_obj = todays["date_obj"].iloc[0]
        # 1. Features for every game today, using only past days
        for g in todays.itertuples():
            f = state.features(g.home_team, g.away_team, g.home_pitcher_id, g.away_pitcher_id, day_obj)
            f["elo_prob"] = state.elo_prob(g.home_team, g.away_team)
            f["home_fip"] = state.pitcher_fip(g.home_pitcher_id)
            f["away_fip"] = state.pitcher_fip(g.away_pitcher_id)
            rows.append(f)
        # 2. Then learn from today's results
        for g in todays.to_dict("records"):
            state.update(g, starter_log(g["game_id"], g["home_pitcher_id"]), starter_log(g["game_id"], g["away_pitcher_id"]))
    return pd.concat([games, pd.DataFrame(rows, index=games.index)], axis=1), state


def log_loss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def fit(df, cols):
    model = LogisticRegression(C=1.0)
    model.fit(df[cols], df["home_win"])
    return model


# ---------- Step 1: Tune settings (never looks at 2026) ----------
print("Tuning settings on 2022-2024, checking on 2025...")
best = None
for k, carry, pcarry, prior in product([4, 6, 8], [0.5, 0.7], [0.4, 0.7], [30, 60]):
    df, _ = run_history(k, carry, pcarry, prior)
    train = df[df["season"].between(2022, 2024)]
    valid = df[df["season"] == 2025]
    model = fit(train, CANDIDATES)
    score = log_loss(model.predict_proba(valid[CANDIDATES])[:, 1], valid["home_win"])
    if best is None or score < best[0]:
        best = (score, k, carry, pcarry, prior)
_, K, CARRY, PCARRY, PRIOR = best
print(f"  Best: K={K}, Elo carryover={CARRY}, pitcher carryover={PCARRY}, prior innings={PRIOR}")


# ---------- Step 2: Keep only features that help on 2025 ----------
# Keep a feature only if removing it makes 2025 noticeably worse (by at least 0.0005).
# Tiny differences are usually noise.
MIN_GAIN = 0.0005
df, state = run_history(K, CARRY, PCARRY, PRIOR)
train_early = df[df["season"].between(2022, 2024)]
valid = df[df["season"] == 2025]
full_valid = log_loss(fit(train_early, CANDIDATES).predict_proba(valid[CANDIDATES])[:, 1], valid["home_win"])

print("\nFEATURE TESTS ON 2025 (change in log loss when removed; positive = the feature helps)")
FEATURES, tested = [], []
for feat in CANDIDATES:
    cols = [c for c in CANDIDATES if c != feat]
    ll = log_loss(fit(train_early, cols).predict_proba(valid[cols])[:, 1], valid["home_win"])
    helps = ll - full_valid >= MIN_GAIN
    tested.append((feat, ll - full_valid, helps))
    print(f"  {feat:<13} {ll - full_valid:+.4f}  -> {'keep' if helps else 'drop'}")
    if helps:
        FEATURES.append(feat)
print(f"  Final features: {FEATURES}")


# ---------- Step 3: Final model, trained on 2022-2025 ----------
train = df[df["season"].between(2022, 2025)]
test = df[df["season"] == 2026].copy()

model = fit(train, FEATURES)
elo_only = fit(train, ["elo_diff"])
test["model_prob"] = model.predict_proba(test[FEATURES])[:, 1]
test["elo_only_prob"] = elo_only.predict_proba(test[["elo_diff"]])[:, 1]


# ---------- Step 4: Grade on 2026 ----------
def grade(p, y):
    acc = ((p >= 0.5) == (y == 1)).mean() * 100
    brier = ((p - y) ** 2).mean()
    return acc, brier, log_loss(p, y)


y = test["home_win"].values
home_rate = train["home_win"].mean()
results = {
    "Always pick home team": np.full(len(test), home_rate),
    "Pick better record": np.where(test["home_record"] >= test["away_record"], 0.55, 0.45),
    "Elo only (carryover + margin)": test["elo_only_prob"].values,
    "Full model": test["model_prob"].values,
}

# Version 1 from the first project: Elo from 1500 every season, K=6, no margin of victory
V1_FILE = "version1/elo_predictions_2026.csv"
v1 = pd.read_csv(V1_FILE) if os.path.exists(V1_FILE) else None

print(f"\n2026 TEST SEASON ({len(test):,} games, never used for training or tuning)")
print(f"{'Model':<32} {'Accuracy':>9} {'Brier':>7} {'LogLoss':>8}")
summary = []
if v1 is not None:
    acc, brier, ll = grade(v1["elo_prob_home"].values, v1["home_win"].astype(int).values)
    print(f"{'Version 1 Elo (README)':<32} {acc:>8.1f}% {brier:>7.4f} {ll:>8.4f}")
    summary.append(("Version 1 Elo", acc, brier, ll))
for name, p in results.items():
    acc, brier, ll = grade(p, y)
    print(f"{name:<32} {acc:>8.1f}% {brier:>7.4f} {ll:>8.4f}")
    summary.append((name, acc, brier, ll))
print(f"{'(Coin flip)':<32} {50.0:>8.1f}% {0.25:>7.4f} {math.log(2):>8.4f}")


print("\nMODEL WEIGHTS (how much each feature moves the odds)")
print(f"  home field (intercept): {model.intercept_[0]:+.3f}")
for feat, coef in zip(FEATURES, model.coef_[0]):
    print(f"  {feat:<13} {coef:+.3f}")


# ---------- Step 5: Calibration ----------
fav = np.where(test["model_prob"] >= 0.5, test["model_prob"], 1 - test["model_prob"])
fav_won = (test["model_prob"] >= 0.5) == (test["home_win"] == 1)
buckets = pd.cut(fav, [0.5, 0.55, 0.6, 0.65, 0.7, 1.0], right=False)
calibration = pd.DataFrame({
    "games": pd.Series(fav_won.values).groupby(buckets, observed=True).size(),
    "predicted": pd.Series(fav).groupby(buckets, observed=True).mean() * 100,
    "actual": pd.Series(fav_won.values).groupby(buckets, observed=True).mean() * 100,
}).round(1)
print("\nCALIBRATION, 2026 (favorite's predicted vs actual win %)")
print(calibration.to_string())


# ---------- Step 6: Starters the model liked most and least (end of 2026) ----------
names = pd.concat([
    games[["home_pitcher_id", "home_pitcher"]].set_axis(["id", "name"], axis=1),
    games[["away_pitcher_id", "away_pitcher"]].set_axis(["id", "name"], axis=1),
]).dropna().drop_duplicates("id").set_index("id")["name"]
qualified = {pid: s for pid, s in state.pitchers.items() if s["ip"] >= 100}
# Add 3.10 so the score reads like a normal FIP / ERA (the model only uses differences)
fips = pd.Series({names.get(pid, pid): state.pitcher_fip(pid) + 3.10 for pid in qualified}).sort_values()
print("\nBEST STARTERS BY MODEL RATING, END OF 2026 (FIP-style, lower = better)")
print(fips.head(5).round(2).to_string())


# ---------- Save predictions, results, and state for daily forecasts ----------
test_cols = ["game_id", "date", "home_team", "away_team", "home_pitcher", "away_pitcher",
             "home_score", "away_score", "home_win"] + CANDIDATES + ["model_prob"]
os.makedirs("results", exist_ok=True)
test[test_cols].to_csv("results/predictions_2026.csv", index=False)

pd.DataFrame(summary, columns=["model", "accuracy", "brier", "log_loss"]).round(4).to_csv("results/results_2026.csv", index=False)
pd.DataFrame(tested, columns=["feature", "logloss_change_when_removed_2025", "kept"]).round(4).to_csv("results/feature_tests_2025.csv", index=False)

saved_state = {
    "settings": {"k": K, "carryover": CARRY, "pitcher_carryover": PCARRY, "prior_ip": PRIOR},
    "model": {"features": FEATURES, "intercept": float(model.intercept_[0]),
              "coefficients": [float(c) for c in model.coef_[0]]},
    "season": int(state.season),
    "elo": dict(state.elo),
    "pitchers": {str(k): v for k, v in state.pitchers.items()},
    "league": state.league,
    "last_game": {t: d.isoformat() for t, d in state.last_game.items()},
    "bullpen": {t: [(d.isoformat(), o) for d, o in v] for t, v in state.bullpen.items()},
    "wins": dict(state.wins),
    "losses": dict(state.losses),
}
with open("results/model_state.json", "w") as f:
    json.dump(saved_state, f)


# ---------- Charts ----------
plt.figure(figsize=(6, 6))
plt.plot([50, 75], [50, 75], "--", color="gray", label="Perfect")
plt.plot(calibration["predicted"], calibration["actual"], "o-", label="Full model")
plt.xlabel("Predicted win % for favorite")
plt.ylabel("Actual win %")
plt.title("Calibration, 2026 Test Season")
plt.legend()
plt.tight_layout()
plt.savefig("results/calibration_v2.png")

plt.figure(figsize=(8, 4.5))
ordered = sorted(summary, key=lambda s: s[1])   # lowest at the bottom, best at the top
labels = [s[0] for s in ordered]
accs = [s[1] for s in ordered]
bars = plt.barh(labels, accs, color=["#2b6cb0" if l == "Full model" else "#bbbbbb" for l in labels])
plt.axvline(50, color="gray", linewidth=0.8)
for bar, a in zip(bars, accs):
    plt.text(a + 0.1, bar.get_y() + bar.get_height() / 2, f"{a:.1f}%", va="center")
plt.xlim(49, max(accs) + 2)
plt.xlabel("Winners picked correctly, 2026 (%)")
plt.title("Model vs Baselines, 2026 Test Season")
plt.tight_layout()
plt.savefig("results/model_comparison.png")

print("\nSaved results to the results folder")
