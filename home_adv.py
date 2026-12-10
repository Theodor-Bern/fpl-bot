"""One-off study: how much more xG do teams create at home? Uses past seasons from vaastav's archive.

Run: python home_adv.py
FPL only has xG since 2022-23, so that's the first season.
"""
import pandas as pd

SEASONS = ["2022-23", "2023-24", "2024-25", "2025-26"]
URL = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/{}/gws/merged_gw.csv"

rows = []
for season in SEASONS:
    df = pd.read_csv(URL.format(season))
    # Sum player xG per match and side -> one row per match, columns False (away) / True (home)
    matches = df.groupby(["fixture", "was_home"])["expected_goals"].sum().unstack()
    # FPL started publishing xG mid 2022-23: earlier matches are all 0, drop them
    matches = matches[matches.sum(axis=1) > 0]
    assert len(matches) > 200, f"{season}: only {len(matches)} matches, grouping went wrong?"
    rows.append({"season": season, "matches": len(matches),
                 "home_xg": matches[True].mean(), "away_xg": matches[False].mean()})

res = pd.DataFrame(rows)
# Total row: weighted by matches, same as pooling all games together
total = {"season": "all", "matches": res["matches"].sum(),
         "home_xg": (res["home_xg"] * res["matches"]).sum() / res["matches"].sum(),
         "away_xg": (res["away_xg"] * res["matches"]).sum() / res["matches"].sum()}
res = pd.concat([res, pd.DataFrame([total])], ignore_index=True)

avg = (res["home_xg"] + res["away_xg"]) / 2
res["home"] = res["home_xg"] / avg  # >1: teams create more at home
res["away"] = res["away_xg"] / avg
print(res.round(3).to_string(index=False))
