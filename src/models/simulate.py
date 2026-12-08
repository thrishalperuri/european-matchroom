"""Project the 2026/27 league phase from the saved match models and SQLite cache."""
import argparse
import json
import os
from pathlib import Path
from uuid import uuid4
from time import perf_counter

import joblib
import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.data.fetcher import DEFAULT_DB, ROOT
from src.data.models import Team, database
from src.features.engineering import FEATURES, build_features, read_cache
from src.models.prediction import score_distribution

ARTIFACTS = ROOT / "artifacts"
STATS = ("points", "goal_difference", "goals_scored", "away_goals", "wins", "away_wins")


def record(table, home, away, x, y):
    """Update (..., club) totals from one observed or vector of sampled scores."""
    points, gd, gf, away_gf, wins, away_wins = table
    home_win, away_win, draw = x > y, y > x, x == y
    points[..., home] += 3 * home_win + draw
    points[..., away] += 3 * away_win + draw
    gd[..., home] += x-y
    gd[..., away] += y-x
    gf[..., home] += x
    gf[..., away] += y
    away_gf[..., away] += y
    wins[..., home] += home_win
    wins[..., away] += away_win
    away_wins[..., away] += away_win


def rank(table, opponents, rng):
    # Article 18: collective opponent totals follow the six club statistics.
    # The cache lacks discipline totals. Draw lots only for residual exact ties.
    keys = [rng.random(table[0].shape)]
    for stat in (2, 1, 0):
        keys.append(-(table[stat] @ opponents))
    keys.extend(-stat for stat in reversed(table))
    return np.lexsort(tuple(keys), axis=1)


def simulate(path=DEFAULT_DB, model_path=ARTIFACTS/"match_models.joblib",
             iterations=5000, seed=None):
    """Return a JSON-ready projection; no file writes or Flask context required."""
    if iterations < 1:
        raise ValueError("iterations must be positive")
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    engine = database(path)
    try:
        games, values = read_cache(engine)
        with Session(engine) as session:
            teams = session.execute(select(Team.id, Team.name).order_by(Team.id)).all()
    finally:
        engine.dispose()
    frame = build_features(games, values)
    season = frame.loc[frame.season == 2026]
    completed = season.loc[season.status == "FINISHED"]
    future = season.loc[season.status == "SCHEDULED"]
    n = len(teams)
    if n != 36 or len(season) != 144 or len(completed)+len(future) != len(season):
        raise ValueError("Expected all 144 league fixtures and 36 clubs")
    if completed[["home_goals","away_goals"]].isna().any().any() or future[
            ["home_goals","away_goals"]].notna().any().any():
        raise ValueError("Match scores disagree with fixture status")
    index = {name: i for i, (_, name) in enumerate(teams)}
    opponents = np.zeros((n,n), dtype=np.int32)
    current = np.zeros((len(STATS),n), dtype=np.int32)
    played = np.zeros(n, dtype=int)
    for m in season.itertuples():
        h, a = index[m.home], index[m.away]
        opponents[h,a] += 1
        opponents[a,h] += 1
        if m.status == "FINISHED":
            record(current,h,a,int(m.home_goals),int(m.away_goals))
            played[[h,a]] += 1
    if opponents.max() != 1 or not np.all(opponents.sum(axis=1) == 8):
        raise ValueError("Expected eight distinct opponents per club")

    bundle = joblib.load(model_path)
    rng = np.random.default_rng(seed)
    table = np.repeat(current[:, None, :], iterations, axis=1)
    if len(future):
        features = future[FEATURES]
        probabilities = bundle["classifier"].predict_proba(features)
        home_rates, away_rates = (model.predict(features) for model in bundle["goals"])
        for m, p, h_rate, a_rate in zip(future.itertuples(), probabilities, home_rates, away_rates):
            grid = score_distribution(h_rate, a_rate, p)
            cdf = np.cumsum(grid.ravel())
            cdf[-1] = 1.0
            cells = np.searchsorted(cdf, rng.random(iterations), side="right")
            x, y = np.divmod(cells, grid.shape[1])
            record(table, index[m.home], index[m.away], x, y)
    order = rank(table, opponents, rng)
    ranks = np.argsort(order, axis=1) + 1
    means = table[:2].mean(axis=1)
    clubs = []
    for i, (team_id, name) in enumerate(teams):
        positions = ranks[:,i]
        clubs.append(dict(team_id=team_id, name=name, current=dict(
            played=int(played[i]), **{key:int(current[j,i]) for j,key in enumerate(STATS)}),
            projected_mean_points=float(means[0,i]), projected_mean_goal_difference=float(means[1,i]),
            direct_r16_pct=float(100*np.mean(positions<=8)),
            knockout_playoff_pct=float(100*np.mean((positions>=9) & (positions<=24))),
            eliminated_pct=float(100*np.mean(positions>=25))))
    return dict(season="2026/27", iterations=iterations, seed=seed, completed_matches=len(completed),
                remaining_matches=len(future), model_trained_through=bundle["trained_through"],
                clubs=sorted(clubs, key=lambda c:(-c["projected_mean_points"],
                                                  -c["projected_mean_goal_difference"],c["name"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--output", type=Path, default=ARTIFACTS/"simulation.json")
    args = parser.parse_args()
    start = perf_counter()
    result = simulate(args.db, iterations=args.iterations, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    staged = args.output.with_name(f".simulation-{uuid4().hex}.tmp")
    try:
        staged.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+"\n",
                          encoding="utf-8")
        os.replace(staged, args.output)
    finally:
        staged.unlink(missing_ok=True)
    print(f"{args.iterations:,} simulations in {perf_counter()-start:.3f}s; saved {args.output}")
