from collections import Counter
import json
import sqlite3
from time import perf_counter

import numpy as np
import pytest

from src.data.fetcher import DEFAULT_DB
from src.models.prediction import score_distribution
from src.models.simulate import STATS, rank, record, simulate


@pytest.fixture(scope="module")
def forecast():
    start = perf_counter()
    result = simulate(seed=42)
    return result, perf_counter()-start


def test_simulation_benchmark_and_zone_totals(forecast):
    result, elapsed = forecast
    assert elapsed < 5, f"5,000 iterations took {elapsed:.3f}s"
    assert (result["iterations"], result["completed_matches"], result["remaining_matches"]) == (5000,90,54)
    clubs = result["clubs"]
    assert len({c["team_id"] for c in clubs}) == 36
    zones = np.array([[c[k] for k in ("direct_r16_pct","knockout_playoff_pct","eliminated_pct")]
                      for c in clubs])
    np.testing.assert_allclose(zones.sum(axis=0), [800,1600,1200], atol=1e-9, rtol=0)
    np.testing.assert_allclose(zones.sum(axis=1), 100, atol=1e-9, rtol=0)
    assert sum(c["projected_mean_goal_difference"] for c in clubs) == pytest.approx(0)
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_starts_from_observed_sqlite_scores(forecast):
    with sqlite3.connect(DEFAULT_DB) as conn:
        rows = conn.execute("""SELECT home_team_id, away_team_id, home_goals, away_goals
                               FROM matches WHERE status='FINISHED' AND season=2026""").fetchall()
    for club in forecast[0]["clubs"]:
        expected = Counter(dict.fromkeys(("played", *STATS), 0))
        for h, a, x, y in rows:
            team = club["team_id"]
            if team not in (h,a):
                continue
            away = team == a
            gf, ga = (y,x) if away else (x,y)
            expected.update(played=1, points=3 if gf>ga else int(gf==ga),
                            goal_difference=gf-ga, goals_scored=gf, away_goals=gf if away else 0,
                            wins=int(gf>ga), away_wins=int(away and gf>ga))
        assert club["current"] == dict(expected)
        assert expected["points"] <= club["projected_mean_points"] <= expected["points"]+9


def test_outcome_masses_and_scoreline_updates():
    p = np.array([0.19,0.33,0.48])
    grid = score_distribution(2.1,0.7,p)
    np.testing.assert_allclose([np.tril(grid,-1).sum(),grid.trace(),np.triu(grid,1).sum()],p)
    stats = np.zeros((6,3,2),dtype=int)
    record(stats,0,1,np.array([3,1,0]),np.array([1,1,2]))
    np.testing.assert_array_equal(stats[:,:,0], [[3,1,0],[2,0,-2],[3,1,0],[0,0,0],[1,0,0],[0,0,0]])
    np.testing.assert_array_equal(stats[:,:,1], [[0,1,3],[-2,0,2],[1,1,2],[1,1,2],[0,0,1],[0,0,1]])


def test_first_differing_tiebreaker_wins():
    table = np.zeros((6,6,2), dtype=int)
    for k in range(6):
        table[k,k,1] = 1
        table[k+1:,k,0] = 20
    order = rank(table,np.array([[0,1],[1,0]]),np.random.default_rng(1))
    assert (order[:,0] == 1).all()


def test_optional_seed_is_reproducible():
    assert simulate(iterations=20,seed=9) == simulate(iterations=20,seed=9)
