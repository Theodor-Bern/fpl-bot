"""Own FDR: expected goals for/against and clean-sheet chance for every upcoming fixture.

Run: python fdr.py  (after python build.py)
Writes table fixture_ratings to data/fpl.db: one row per team per unplayed fixture.
Fixtures with bookmaker odds (usually only the next round) use the market (W_MARKET),
the rest the own model: this season's xG plus last season at a lower weight (W_PRIOR).
"""
import sqlite3
from math import factorial

import numpy as np
import pandas as pd

from build import latest_run
from fetch import PREV_SEASON, RAW

DB = "data/fpl.db"

HOME, AWAY = 1.10, 0.90  # from home_adv.py, 4 seasons pooled
# Last season's matches count 1/5 of this season's. Backtest 2026-27: best at 0.2-0.3,
# big gain early in the season (few matches), small after GW8
W_PRIOR = 0.2
# Backtest 2025-26 + 2026-27: market beat the own model on goals and clean sheets,
# 75-100% market were all equal within noise
W_MARKET = 1.0
# football-data names -> FPL names (teams.name). Others are the same in both.
ODDS_NAMES = {"Man United": "Man Utd", "Tottenham": "Spurs", "Coventry": "Coventry City",
              "Hull": "Hull City", "Ipswich": "Ipswich Town"}

# Probability grids for every pair of expected goals (home, away) on a 0.05..4 grid
GRID = np.arange(0.05, 4.0, 0.02)
_k = np.arange(11)  # 0..10 goals, more is negligible
_P = np.exp(-GRID[:, None]) * GRID[:, None] ** _k / np.array([factorial(i) for i in _k])  # Poisson
P_HOME = _P @ np.tril(np.ones((11, 11)), -1) @ _P.T  # P(home goals > away goals)
P_AWAY = _P @ np.triu(np.ones((11, 11)), 1) @ _P.T
P_OVER = _P @ (np.add.outer(_k, _k) >= 3) @ _P.T      # P(3+ goals in total)


def implied_xg(odds):
    """Odds rows (AvgH/D/A, Avg>2.5, Avg<2.5) -> expected goals home/away.

    Finds the (home, away) expected goals whose Poisson probabilities best match the odds.
    """
    inv = 1 / odds[["AvgH", "AvgD", "AvgA"]].values
    p = inv / inv.sum(axis=1, keepdims=True)  # bookmaker margin makes 1/odds sum to >1, scale to 1
    ou = 1 / odds[["Avg>2.5", "Avg<2.5"]].values
    p_over = ou[:, 0] / ou.sum(axis=1)
    xg_h, xg_a = [], []
    for ph, pa, po in zip(p[:, 0], p[:, 2], p_over):
        err = (P_HOME - ph) ** 2 + (P_AWAY - pa) ** 2 + (P_OVER - po) ** 2
        i, j = np.unravel_index(err.argmin(), err.shape)
        assert err[i, j] < 1e-3, f"odds don't fit a Poisson match ({ph:.2f}/{pa:.2f}/{po:.2f}), bad odds?"
        xg_h.append(GRID[i])
        xg_a.append(GRID[j])
    return xg_h, xg_a


def load_odds(teams):
    """Premier League odds from the latest fetch -> home/away team ids + market xG. Empty if none."""
    path = latest_run() / "odds.csv"
    if not path.exists():
        return pd.DataFrame(columns=["team_h", "team_a", "mkt_h", "mkt_a"])
    odds = pd.read_csv(path, encoding="utf-8-sig")  # file starts with a BOM, else column 1 isn't "Div"
    odds = odds[odds["Div"] == "E0"].dropna(subset=["AvgH", "AvgD", "AvgA", "Avg>2.5", "Avg<2.5"])
    ids = teams.set_index("name")["id"]
    home = odds["HomeTeam"].replace(ODDS_NAMES).map(ids)
    away = odds["AwayTeam"].replace(ODDS_NAMES).map(ids)
    # A new promoted team with a different name on football-data: add it to ODDS_NAMES
    unknown = set(odds["HomeTeam"][home.isna()]) | set(odds["AwayTeam"][away.isna()])
    assert not unknown, f"odds team names not in FPL, add to ODDS_NAMES: {unknown}"
    mkt_h, mkt_a = implied_xg(odds)
    return pd.DataFrame({"team_h": home.values, "team_a": away.values, "mkt_h": mkt_h, "mkt_a": mkt_a})


def load_prior(teams):
    """Last season -> one row per team per match: team id, r_for, r_against (xG / that season's avg).

    Promoted teams have no PL history, so they get last season's relegated teams' rows.
    """
    path = RAW / "vaastav" / f"{PREV_SEASON}.csv"
    if not path.exists():
        print(f"No {path}, using this season only (run fetch.py)")
        return pd.DataFrame(columns=["team", "r_for", "r_against"])
    # Sum player xG per match and side, then pair each team with its opponent's xG
    g = pd.read_csv(path).groupby(["fixture", "team"], as_index=False)["expected_goals"].sum()
    g = g.merge(g, on="fixture", suffixes=("", "_opp"))
    g = g[g["team"] != g["team_opp"]]
    assert len(g) == 760, f"{len(g)} team-matches, expected 380 matches x 2"
    # Divide by that season's own average: seasons differ in goal level, compare relative strength
    avg = g["expected_goals"].mean()
    prior = pd.DataFrame({"team": g["team"].map(teams.set_index("name")["id"]),  # same FPL names
                          "r_for": g["expected_goals"] / avg, "r_against": g["expected_goals_opp"] / avg})
    relegated = prior[prior["team"].isna()]
    promoted = set(teams["id"]) - set(prior["team"])
    # Equal counts, else a team was renamed and would be treated as relegated + promoted
    assert len(promoted) == g["team"][prior["team"].isna()].nunique(), "team names changed between seasons?"
    out = pd.concat([prior.dropna(subset=["team"])] + [relegated.assign(team=t) for t in promoted])
    return out.astype({"team": int})  # NaN made it float; ids must match team_gw's ints


if __name__ == "__main__":
    with sqlite3.connect(DB) as con:
        df = pd.read_sql("SELECT * FROM team_gw", con)
        teams = pd.read_sql("SELECT id, name, short_name FROM teams", con)
        fx = pd.read_sql("SELECT id, event, team_h, team_a FROM fixtures WHERE finished = 0", con)
    n_fixtures = len(fx)  # counted before the merges, which would silently drop unmatched fixtures

    league_avg = df["xg_for"].mean()

    # 1.0 = league average. attack > 1: creates more. defence > 1: concedes MORE (worse).
    # Weighted average: this season's matches weight 1, last season's W_PRIOR
    # ponytail: plain averages ignore opponent strength; tested, the adjusted version wasn't better
    cur = df.assign(r_for=df["xg_for"] / league_avg, r_against=df["xg_against"] / league_avg, w=1.0)
    rows = pd.concat([cur, load_prior(teams).assign(w=W_PRIOR)])
    rows = rows.assign(f=rows["r_for"] * rows["w"], a=rows["r_against"] * rows["w"]).groupby("team")
    strength = pd.DataFrame({"attack": rows["f"].sum() / rows["w"].sum(),
                             "defence": rows["a"].sum() / rows["w"].sum()})

    # Attach both teams' strengths to each fixture
    s = strength[["attack", "defence"]]
    fx = fx.merge(s.add_suffix("_h"), left_on="team_h", right_index=True)
    fx = fx.merge(s.add_suffix("_a"), left_on="team_a", right_index=True)

    # Own model: a team's xG = its own attack x the opponent's defence
    fx["xg_h"] = league_avg * fx["attack_h"] * fx["defence_a"] * HOME
    fx["xg_a"] = league_avg * fx["attack_a"] * fx["defence_h"] * AWAY

    # Where odds exist, blend in the market. A home/away pair is played once a season,
    # so it identifies the fixture. how="left": fixtures without odds keep the own model
    fx = fx.merge(load_odds(teams), on=["team_h", "team_a"], how="left")
    fx["odds"] = fx["mkt_h"].notna()
    fx.loc[fx["odds"], "xg_h"] = W_MARKET * fx["mkt_h"] + (1 - W_MARKET) * fx["xg_h"]
    fx.loc[fx["odds"], "xg_a"] = W_MARKET * fx["mkt_a"] + (1 - W_MARKET) * fx["xg_a"]

    # One row per team per fixture, same shape as team_gw
    home = pd.DataFrame({"fixture": fx["id"], "event": fx["event"], "team": fx["team_h"],
                         "opponent": fx["team_a"], "was_home": 1,
                         "xg_for": fx["xg_h"], "xg_against": fx["xg_a"], "odds": fx["odds"]})
    away = pd.DataFrame({"fixture": fx["id"], "event": fx["event"], "team": fx["team_a"],
                         "opponent": fx["team_h"], "was_home": 0,
                         "xg_for": fx["xg_a"], "xg_against": fx["xg_h"], "odds": fx["odds"]})

    ratings = pd.concat([home, away], ignore_index=True)
    ratings["cs_prob"] = np.exp(-ratings["xg_against"])  # Poisson: P(0 goals) = e^-xG

    assert len(ratings) == 2 * n_fixtures, "a fixture lost a side in the merge (team without strength?)"
    assert ratings[["xg_for", "xg_against"]].notna().all().all(), "missing xG"

    with sqlite3.connect(DB) as con:
        ratings.to_sql("fixture_ratings", con, if_exists="replace", index=False)
    print(f"fixture_ratings: {len(ratings)} rows, {fx['odds'].sum()} fixtures with odds")

    # Look at the next gameweek with team names
    next_gw = ratings[ratings["event"] == ratings["event"].min()]
    next_gw = next_gw.merge(teams, left_on="team", right_on="id")
    print(next_gw.sort_values("cs_prob", ascending=False)
          [["event", "short_name", "was_home", "odds", "xg_for", "xg_against", "cs_prob"]]
          .round(2).to_string(index=False))
