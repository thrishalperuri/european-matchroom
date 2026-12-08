"""Pre-match UCL features. A UTC calendar date is the smallest observation batch."""
from collections import defaultdict
from itertools import groupby
from math import log

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session, aliased

from src.data.models import HistoricalMatch, Match, SquadValue, Team

STATS = ("xg_or_goals", "xga_or_goals", "goal_difference", "points")
SPANS = (5, 10)
FEATURES = [f"{side}_{stat}_ema{span}" for side in ("home", "away")
            for span in SPANS for stat in STATS] + [
                "elo_difference", "home_ucl_rest_days", "away_ucl_rest_days",
                "rest_advantage", "squad_value_log_ratio"]


def read_cache(engine):
    home, away = aliased(Team), aliased(Team)
    current = select(Match.season, Match.matchday, Match.match_date, home.name.label("home"),
                     away.name.label("away"), Match.home_goals, Match.away_goals,
                     Match.home_xg, Match.away_xg, Match.status).join_from(
                         Match, home, Match.home_team_id == home.id).join(away, Match.away_team_id == away.id)
    with Session(engine) as session:
        games = [dict(r) for r in session.execute(current).mappings()]
        for m in session.scalars(select(HistoricalMatch)):
            row = {c.name: getattr(m, c.name) for c in HistoricalMatch.__table__.columns}
            games.append(dict(row, status="FINISHED"))
        values = [(v.available_on, v.club, v.value_eur) for v in session.scalars(select(SquadValue))]
    return games, values


def build_features(games, valuations=()):
    ratings = defaultdict(lambda: 1500.0)
    form, last_played, values = {}, {}, {}
    observations = iter(sorted(valuations))
    value = next(observations, None)
    output = []
    for day, batch in groupby(sorted(games, key=lambda m: (m["match_date"], m["home"])),
                              key=lambda m: m["match_date"]):
        batch = list(batch)
        while value and value[0] < day:
            values[value[1]] = value[2]
            value = next(observations, None)
        for m in batch:
            h, a = m["home"], m["away"]
            row = dict(m)
            for side, club in (("home", h), ("away", a)):
                for span in SPANS:
                    for stat, number in zip(STATS, form.get((club, span), [np.nan]*len(STATS))):
                        row[f"{side}_{stat}_ema{span}"] = number
                last = last_played.get((club, m["season"]))
                row[f"{side}_ucl_rest_days"] = (day-last).days if last else np.nan
            row["elo_difference"] = ratings[h] - ratings[a]
            row["rest_advantage"] = row["home_ucl_rest_days"] - row["away_ucl_rest_days"]
            row["squad_value_log_ratio"] = log(values[h]/values[a]) if h in values and a in values else np.nan
            output.append(row)
        # Commit observations only after every pre-match feature vector for today exists.
        for m in batch:
            if m["status"] != "FINISHED":
                continue
            h, a, x, y = m["home"], m["away"], m["home_goals"], m["away_goals"]
            hx = x if pd.isna(m["home_xg"]) else m["home_xg"]
            ax = y if pd.isna(m["away_xg"]) else m["away_xg"]
            expected = 1 / (1 + 10 ** ((ratings[a] - ratings[h] - 60) / 400))
            delta = 24 * ((1 if x > y else 0.5 if x == y else 0) - expected)
            ratings[h] += delta
            ratings[a] -= delta
            for club, gf, ga, attack, defence in ((h,x,y,hx,ax), (a,y,x,ax,hx)):
                observed = np.array([attack, defence, gf-ga, 3 if gf>ga else int(gf==ga)])
                for span in SPANS:
                    key = (club, span)
                    previous = form.get(key, observed)
                    form[key] = previous + 2/(span+1) * (observed-previous)
                last_played[club, m["season"]] = day
    return pd.DataFrame(output)
