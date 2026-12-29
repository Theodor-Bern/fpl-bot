"""xP model: expected FPL points per player per upcoming fixture.

Run: python xp.py  (after python fdr.py)
Step 1: expected minutes. Step 2: output per 90 minutes. Step 3: defensive contributions.
Step 4: combine with fixture_ratings and FPL's scoring rules -> table player_xp.
"""
import json
import sqlite3

import numpy as np
import pandas as pd

from build import latest_run

pd.set_option("display.width", None)  # show all columns instead of "..."

DB = "data/fpl.db"
# Stats summed per player and turned into per-90 rates
RATE_COLS = ["expected_goals", "expected_assists", "bonus", "saves", "yellow_cards", "red_cards"]
# Few minutes = noisy rate (10 min with 0.5 xG -> 4.5 xG/90). Every player starts with this many
# minutes at his position's average rate, so low-minute players are pulled toward the average.
# Tuned on 2025-26 (1st half predicting 2nd half): xG/xA best at ~450 (flat 270-630),
# bonus is so noisy it wants 2000+. saves/cards untested, ponytail: tune them in the xP backtest
PRIOR_MIN = {"expected_goals": 450, "expected_assists": 450, "bonus": 2000,
             "saves": 450, "yellow_cards": 450, "red_cards": 450}
# Defcon points need this many defensive contributions in a match. Verified on player_gw:
# rebuilding FPL points from the stats matches every row once these are used. GKP can't get them
DEFCON = {"DEF": 10, "MID": 12, "FWD": 12}
# Each player starts with this many 60+ min matches at his position's hit rate.
# Tuned on 2025-26 (1st half predicting 2nd half): best at 3-5
PRIOR_GAMES = 4

with sqlite3.connect(DB) as con:
    pgw = pd.read_sql(f"SELECT element, event, fixture, minutes, defensive_contribution, {', '.join(RATE_COLS)} FROM player_gw", con)
    players = pd.read_sql("SELECT id, web_name, pos, team_id, status, chance_of_playing_next_round FROM players", con)
    ratings = pd.read_sql("SELECT * FROM fixture_ratings", con)
    team_avg = pd.read_sql("SELECT team, AVG(xg_for) AS avg_for, AVG(xg_against) AS avg_against FROM team_gw GROUP BY team", con)
# FPL's own scoring rules (points per goal by position etc.), so rule changes are picked up
SCORING = json.loads((latest_run() / "bootstrap.json").read_text())["game_config"]["scoring"]

# --- Step 1: expected minutes ---
# Last 5 matches per player (rows exist also for matches he didn't play, with 0 minutes)
recent = pgw.sort_values(["event", "fixture"]).groupby("element").tail(5)
mins = recent.groupby("element").agg(
    p_play=("minutes", lambda m: (m > 0).mean()),
    p60=("minutes", lambda m: (m >= 60).mean()),
    exp_min=("minutes", "mean"),  # what goals/assists scale with: a 20-min sub gets 2/9 of his rate
)

players = players.merge(mins, left_on="id", right_index=True, how="left")
players[["p_play", "p60", "exp_min"]] = players[["p_play", "p60", "exp_min"]].fillna(0)  # no rows = no minutes this season

# ponytail: chance applies to the next round only, but is used for all; parse the return date in news later
# FPL's flag vs how often regulars actually played (GW6-15 snapshots): 75% flags played only ~half the time
CHANCE_MAP = {75: 55}
chance = players["chance_of_playing_next_round"].replace(CHANCE_MAP) / 100
players["p_play"] *= chance
players["p60"] *= chance
players["exp_min"] *= chance

# --- Step 2: output per 90 minutes (whole season: goals/assists are too noisy for 5 matches) ---
# reindex: every player gets a row, 0 for those without minutes
totals = pgw.groupby("element")[["minutes"] + RATE_COLS].sum().reindex(players["id"], fill_value=0)
pos = players.set_index("id")["pos"]
# Position average per minute, from all players at that position
pos_rate = totals.groupby(pos)[RATE_COLS].sum().div(totals.groupby(pos)["minutes"].sum(), axis=0)
prior_min = pd.Series(PRIOR_MIN)[RATE_COLS]
prior = pos_rate.loc[pos].values * prior_min.values  # output of prior_min average minutes
# Each column gets its own prior minutes: (own output + prior output) / (own minutes + prior minutes)
per90 = (totals[RATE_COLS] + prior) / (totals["minutes"].values[:, None] + prior_min.values) * 90
players = players.merge(per90.add_suffix("_90"), left_on="id", right_index=True)

# --- Step 3: defensive contributions: P(reaching the threshold) in a 60+ min match ---
# ponytail: sub appearances ignored, a sub rarely reaches 10-12
full = pgw[pgw["minutes"] >= 60].merge(players[["id", "pos"]], left_on="element", right_on="id")
full["hit"] = full["defensive_contribution"] >= full["pos"].map(DEFCON)  # GKP -> NaN -> False
dc = full.groupby("element")["hit"].agg(["sum", "size"]).reindex(players["id"], fill_value=0)
dc_pos_rate = full.groupby("pos")["hit"].mean().reindex(pos.unique(), fill_value=0)  # GKP: 0
players["p_defcon"] = ((dc["sum"] + dc_pos_rate.loc[pos].values * PRIOR_GAMES)
                       / (dc["size"] + PRIOR_GAMES)).values

# --- Step 4: xP per player per upcoming fixture ---
# One row per player per fixture of his team (a double gameweek gives two rows)
xp = players.merge(ratings, left_on="team_id", right_on="team").merge(team_avg, on="team")
pts = lambda rule: xp["pos"].map(SCORING[rule]) if isinstance(SCORING[rule], dict) else SCORING[rule]
on_pitch = xp["exp_min"] / 90
# His per-90 rates were made with his team's usual chances; scale by this fixture's chances
att = xp["xg_for"] / xp["avg_for"]


def e_floor(lam, per):
    """E[floor(X / per)] for X ~ Poisson(lam): FPL scores per 2 goals conceded, per 3 saves."""
    k = np.arange(21)  # P(X > 20) is negligible for lam up to ~8
    pmf = np.exp(-lam[:, None]) * lam[:, None] ** k / np.cumprod(np.r_[1, k[1:]])
    return (pmf * (k // per)).sum(axis=1)


xp["pts_minutes"] = xp["p60"] * SCORING["long_play"] + (xp["p_play"] - xp["p60"]) * SCORING["short_play"]
xp["pts_goals"] = xp["expected_goals_90"] * on_pitch * att * pts("goals_scored")
xp["pts_assists"] = xp["expected_assists_90"] * on_pitch * att * pts("assists")
xp["pts_cs"] = xp["p60"] * xp["cs_prob"] * pts("clean_sheets")  # needs 60+ minutes
xp["pts_conceded"] = e_floor((xp["xg_against"] * on_pitch).values, 2) * pts("goals_conceded")
# Expected saves this fixture: his saves/90, scaled by how much this opponent is expected to create
xp["pts_saves"] = e_floor((xp["saves_90"] * on_pitch * xp["xg_against"] / xp["avg_against"]).values, 3) * pts("saves")
xp["pts_defcon"] = xp["p60"] * xp["p_defcon"] * pts("defensive_contribution")
xp["pts_bonus"] = xp["bonus_90"] * on_pitch * pts("bonus")
xp["pts_cards"] = (xp["yellow_cards_90"] * pts("yellow_cards") + xp["red_cards_90"] * pts("red_cards")) * on_pitch
# ponytail: penalties and own goals left out, add penalty takers (penalties_order) later
parts = [c for c in xp.columns if c.startswith("pts_")]
xp["xp"] = xp[parts].sum(axis=1)

out = xp[["id", "fixture", "event", "team", "opponent", "was_home"] + parts + ["xp"]].rename(columns={"id": "element"})
assert not out["xp"].isna().any(), "missing xP, a player or team without data?"
with sqlite3.connect(DB) as con:
    out.to_sql("player_xp", con, if_exists="replace", index=False)
print(f"player_xp: {len(out)} rows")

# Check: next gameweek, best overall and best per position
nxt = xp[xp["event"] == xp["event"].min()].copy()
show = ["web_name", "pos", "exp_min", "pts_minutes", "pts_goals", "pts_assists", "pts_cs", "pts_saves", "pts_defcon", "pts_bonus", "xp"]
print(f"\nGW{nxt['event'].iloc[0]} top 15:")
print(nxt.sort_values("xp", ascending=False)[show].head(15).round(2).to_string(index=False))
for p in ["GKP", "DEF", "MID", "FWD"]:
    print(f"\n{p} top 5:")
    print(nxt[nxt["pos"] == p].sort_values("xp", ascending=False)[show].head(5).round(2).to_string(index=False))
