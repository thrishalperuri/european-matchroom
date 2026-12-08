from datetime import date

import joblib
import numpy as np
import pandas as pd
import pytest

from src.data.fetcher import ROOT, initialize, read_json
from src.data.models import database
from src.features.engineering import FEATURES, build_features, read_cache
from src.models.prediction import predict_match
from src.models.train import chronological_folds, train


def fixture(day, home, away, goals=(2, 0), xg=(None, None)):
    return dict(season=2025, matchday=day, match_date=date(2025, 10, day), home=home, away=away,
                home_goals=goals[0], away_goals=goals[1], home_xg=xg[0], away_xg=xg[1],
                status="FINISHED" if goals[0] is not None else "SCHEDULED")


def test_features_only_read_earlier_completed_results():
    games = [fixture(1, "A", "B"), fixture(2, "A", "C"), fixture(3, "D", "A")]
    reference = build_features(games)
    changed = build_features([games[0], fixture(2, "A", "C", (0, 7), (0.1, 5.1)), games[2]])
    pd.testing.assert_frame_equal(reference.loc[:1, FEATURES], changed.loc[:1, FEATURES])
    assert reference.loc[2, "elo_difference"] != changed.loc[2, "elo_difference"]
    # Even a second fixture sharing a club on a date cannot see that day's first score.
    same_day = build_features([games[0], fixture(1, "C", "A")])
    assert same_day.elo_difference.tolist() == [0, 0]
    assert same_day.home_points_ema5.isna().all()
    scheduled = build_features([games[0], fixture(2, "A", "C", (None, None)), games[2]])
    assert scheduled.loc[2, "away_ucl_rest_days"] == 2
    assert scheduled.loc[2, "away_points_ema5"] == 3


def test_real_xg_zero_missing_proxy_and_dated_valuations():
    games = [fixture(1, "A", "B", (3, 1), (0.0, None)), fixture(2, "A", "B", (2, 1)),
             fixture(3, "A", "B")]
    values = [(date(2025,10,1), "A", 200), (date(2025,10,1), "B", 100),
              (date(2025,10,3), "B", 400)]
    frame = build_features(games, values)
    assert frame.loc[0, ["home_xg_or_goals_ema5","squad_value_log_ratio"]].isna().all()
    assert frame.loc[1,"home_xg_or_goals_ema5"] == 0
    assert frame.loc[1,"home_xga_or_goals_ema5"] == 1
    assert frame.loc[2,"home_xg_or_goals_ema5"] == pytest.approx(2*2/6)
    assert frame.loc[2,"home_xg_or_goals_ema10"] == pytest.approx(2*2/11)
    assert frame.loc[2,"squad_value_log_ratio"] == pytest.approx(np.log(2))


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "cache.sqlite3"
    initialize(path)
    engine = database(path)
    try:
        games, values = read_cache(engine)
    finally:
        engine.dispose()
    return path, build_features(games, values)


def test_historical_import_and_fold_boundaries(cache):
    _, frame = cache
    history = frame[frame.season < 2026]
    source = read_json(ROOT/"seasons.json")
    extracted = {(m.season,m.matchday,m.home,m.away,m.home_goals,m.away_goals)
                 for m in history.itertuples() if m.matchday <= 5}
    assert extracted == {(s["year"], *m) for s in source[:-1] for m in s["matches"]}
    assert len(history) == 1536
    for t,c in chronological_folds(history):
        assert history.iloc[t].match_date.max() < history.iloc[c].match_date.min()
        assert history.iloc[c].match_date.max() < frame.loc[frame.season==2026, "match_date"].min()


def test_train_reload_predict_and_calibration(cache, tmp_path):
    path, frame = cache
    report = train(path, tmp_path)
    assert report["held_out_matches"] == 90 and report["production_matches"] == 1626
    assert 0 < report["classifier"]["log_loss"] and 0 <= report["classifier"]["brier_score"] <= 2
    for bins in report["calibration_bins"].values():
        assert sum(b["count"] for b in bins) == 90
    bundle = joblib.load(tmp_path/"match_models.joblib")
    upcoming = frame[frame.status=="SCHEDULED"]
    p = bundle["classifier"].predict_proba(upcoming[FEATURES])
    np.testing.assert_allclose(p.sum(axis=1), 1)
    assert p.shape == (54, 3) and (p >= 0).all()
    forecast = predict_match(bundle, upcoming.iloc[:1])
    assert sum(forecast["probabilities"].values()) == pytest.approx(1)
    scores = forecast["scorelines"]
    probs = [s["probability"] for s in scores]
    assert len({(s["home"], s["away"]) for s in scores}) == 5
    assert probs == sorted(probs, reverse=True) and min(probs) > 0 and sum(probs) < 1
