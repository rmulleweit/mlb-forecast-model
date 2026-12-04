# MLB Forecast Project - Features
# Everything the model knows about a game BEFORE first pitch.
# The LeagueState walks through the season one day at a time:
#   1. features(game)  -> uses only what has already happened
#   2. update(game)    -> learns from the result after the day is over

import math
from collections import defaultdict
from datetime import date, timedelta

# Teams that changed names: map old names to the current ones
TEAM_RENAMES = {"Cleveland Indians": "Cleveland Guardians", "Oakland Athletics": "Athletics"}

START_RATING = 1500


class LeagueState:
    def __init__(self, k=6, carryover=0.6, pitcher_carryover=0.6, prior_ip=40):
        self.k = k                                  # how fast Elo ratings move
        self.carryover = carryover                  # share of last season's Elo kept (rest goes back to 1500)
        self.pitcher_carryover = pitcher_carryover  # share of last season's pitcher stats kept
        self.prior_ip = prior_ip                    # innings of "league average" every pitcher starts with

        self.season = None
        self.elo = defaultdict(lambda: START_RATING)
        # Pitcher totals: innings, home runs, walks + hit batters, strikeouts
        self.pitchers = defaultdict(lambda: {"ip": 0.0, "hr": 0.0, "bb": 0.0, "k": 0.0})
        self.league = {"ip": 0.0, "hr": 0.0, "bb": 0.0, "k": 0.0}
        self.last_game = {}                         # team -> date of its last game
        self.bullpen = defaultdict(list)            # team -> list of (date, relief outs)
        self.wins = defaultdict(int)
        self.losses = defaultdict(int)

    # ---------- New season ----------
    def new_season(self, season):
        if self.season is not None:
            for team in list(self.elo):
                self.elo[team] = START_RATING + self.carryover * (self.elo[team] - START_RATING)
            for p in self.pitchers.values():
                for stat in p:
                    p[stat] *= self.pitcher_carryover
            for stat in self.league:
                self.league[stat] *= self.pitcher_carryover
        self.season = season
        self.last_game = {}
        self.bullpen = defaultdict(list)
        self.wins = defaultdict(int)
        self.losses = defaultdict(int)

    # ---------- Pitcher quality ----------
    def league_fip_rate(self):
        """League average FIP-style rate. Before any data, use a typical value."""
        if self.league["ip"] < 100:
            return 1.0
        lg = self.league
        return (13 * lg["hr"] + 3 * lg["bb"] - 2 * lg["k"]) / lg["ip"]

    def pitcher_fip(self, pitcher_id):
        """FIP-style score (lower = better), blended toward league average for small samples.
        FIP uses only strikeouts, walks and home runs: the outcomes a pitcher controls most."""
        lg_rate = self.league_fip_rate()
        if pitcher_id is None or (isinstance(pitcher_id, float) and math.isnan(pitcher_id)):
            return lg_rate
        p = self.pitchers.get(int(pitcher_id))
        if p is None:
            return lg_rate
        raw = 13 * p["hr"] + 3 * p["bb"] - 2 * p["k"]
        return (raw + self.prior_ip * lg_rate) / (p["ip"] + self.prior_ip)

    # ---------- Rest and bullpen ----------
    def rest_days(self, team, game_date):
        last = self.last_game.get(team)
        if last is None:
            return 3
        return min((game_date - last).days - 1, 3)   # 0 = played yesterday, capped at 3

    def bullpen_outs_last3(self, team, game_date):
        cutoff = game_date - timedelta(days=3)
        return sum(outs for d, outs in self.bullpen[team] if d >= cutoff)

    # ---------- Features for one game (before it is played) ----------
    def features(self, home, away, home_pitcher, away_pitcher, game_date):
        return {
            "elo_diff": (self.elo[home] - self.elo[away]) / 100,
            "sp_diff": self.pitcher_fip(away_pitcher) - self.pitcher_fip(home_pitcher),   # + = home starter better
            "rest_diff": self.rest_days(home, game_date) - self.rest_days(away, game_date),
            "bullpen_diff": (self.bullpen_outs_last3(away, game_date) - self.bullpen_outs_last3(home, game_date)) / 10,
            "home_record": self.record(home),
            "away_record": self.record(away),
        }

    def record(self, team):
        w, l = self.wins[team], self.losses[team]
        return w / (w + l) if w + l else 0.5

    def elo_prob(self, home, away, home_edge=24):
        gap = self.elo[home] + home_edge - self.elo[away]
        return 1 / (1 + 10 ** (-gap / 400))

    # ---------- Learn from a finished game ----------
    def update(self, g, home_starter_log=None, away_starter_log=None):
        home, away = g["home_team"], g["away_team"]
        game_date = g["date_obj"]
        home_won = g["home_score"] > g["away_score"]

        # Elo: winner takes points from loser, scaled by margin of victory
        p_home = self.elo_prob(home, away)
        margin = abs(g["home_score"] - g["away_score"])
        change = self.k * math.log(margin + 1) * ((1 if home_won else 0) - p_home)
        self.elo[home] += change
        self.elo[away] -= change

        # Records
        if home_won:
            self.wins[home] += 1
            self.losses[away] += 1
        else:
            self.wins[away] += 1
            self.losses[home] += 1

        # Starting pitchers' stats
        for log in (home_starter_log, away_starter_log):
            if log is None:
                continue
            ip = log["outs"] / 3
            p = self.pitchers[int(log["pitcher_id"])]
            for stat, value in (("ip", ip), ("hr", log["home_runs"]), ("bb", log["walks"] + log["hit_by_pitch"]), ("k", log["strikeouts"])):
                p[stat] += value
                self.league[stat] += value

        # Bullpen workload: outs the team recorded minus the starter's outs
        innings = g["innings"] if g["innings"] == g["innings"] else 9
        home_def_outs = innings * 3
        away_def_outs = innings * 3 - (3 if home_won else 0)   # bottom of the last inning often not played
        home_start_outs = home_starter_log["outs"] if home_starter_log is not None else 15
        away_start_outs = away_starter_log["outs"] if away_starter_log is not None else 15
        self.bullpen[home].append((game_date, max(home_def_outs - home_start_outs, 0)))
        self.bullpen[away].append((game_date, max(away_def_outs - away_start_outs, 0)))

        self.last_game[home] = game_date
        self.last_game[away] = game_date


def to_date(text):
    y, m, d = map(int, text.split("-"))
    return date(y, m, d)
