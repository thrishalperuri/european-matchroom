"""Fit and evaluate the match models using expanding, date-grouped folds."""
import argparse
import json
import os
from pathlib import Path
import shutil
from uuid import uuid4

import joblib
import numpy as np
from lightgbm import LGBMClassifier, LGBMRegressor
from scipy.stats import poisson
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import log_loss
from sklearn.model_selection import TimeSeriesSplit

from src.data.fetcher import DEFAULT_DB, ROOT
from src.data.models import database
from src.features.engineering import FEATURES, build_features, read_cache
from src.models.prediction import OUTCOMES

PARAMETERS = dict(n_estimators=90, learning_rate=0.035, num_leaves=7, min_child_samples=35,
                  reg_lambda=2.0, verbosity=-1, random_state=42, n_jobs=1)


def chronological_folds(frame):
    days = np.array(sorted(frame.match_date.unique()))
    for train, calibration in TimeSeriesSplit(n_splits=3).split(days):
        yield (np.flatnonzero(frame.match_date.isin(days[train])),
               np.flatnonzero(frame.match_date.isin(days[calibration])))


def labels(frame):
    return np.where(frame.home_goals > frame.away_goals, 0,
                    np.where(frame.home_goals == frame.away_goals, 1, 2))


def fit(frame):
    X = frame[FEATURES]
    splits = list(chronological_folds(frame))
    classifier = CalibratedClassifierCV(LGBMClassifier(**PARAMETERS), method="sigmoid",
                                        cv=splits, ensemble=True)
    classifier.fit(X, labels(frame))
    goals = [LGBMRegressor(objective="poisson", **PARAMETERS).fit(X, frame[col])
             for col in ("home_goals", "away_goals")]
    return dict(classifier=classifier, goals=goals, features=FEATURES, outcomes=OUTCOMES,
                trained_through=str(frame.match_date.max()))


def metrics(y, p):
    return {"log_loss": float(log_loss(y, p, labels=[0,1,2])),
            "brier_score": float(np.mean(np.sum((np.eye(3)[y]-p)**2, axis=1)))}


def calibration_bins(y, p):
    summary = {}
    for i, outcome in enumerate(OUTCOMES):
        bins = []
        indices = np.minimum((p[:, i]*10).astype(int), 9)
        for b in range(10):
            mask = indices == b
            bins.append(dict(lower=b/10, upper=(b+1)/10, count=int(mask.sum()),
                             mean_probability=float(p[mask,i].mean()) if mask.any() else None,
                             observed_frequency=float((y[mask]==i).mean()) if mask.any() else None))
        summary[outcome] = bins
    return summary


def train(path=DEFAULT_DB, output=ROOT/"artifacts"):
    if not Path(path).is_file():
        raise FileNotFoundError("Initialize the SQLite cache with python -m src.data.fetcher --init")
    engine = database(path)
    try:
        games, values = read_cache(engine)
    finally:
        engine.dispose()
    frame = build_features(games, values)
    completed = frame.loc[frame.status=="FINISHED"].reset_index(drop=True)
    prior = completed.loc[completed.season < 2026].reset_index(drop=True)
    holdout = completed.loc[completed.season == 2026]
    if prior.empty or holdout.empty or prior.match_date.max() >= holdout.match_date.min():
        raise ValueError("Expected dated historical results followed by a 2026/27 holdout")
    evaluation_model = fit(prior)
    y = labels(holdout)
    p = evaluation_model["classifier"].predict_proba(holdout[FEATURES])
    rates = [reg.predict(holdout[FEATURES]) for reg in evaluation_model["goals"]]
    base = np.bincount(labels(prior), minlength=3)/len(prior)
    report = dict(
        training_matches=len(prior), held_out_matches=len(y), evaluation_season="2026/27",
        held_out_from=str(holdout.match_date.min()), held_out_through=str(holdout.match_date.max()),
        classifier=metrics(y,p), historical_frequency_baseline=metrics(y,np.tile(base,(len(y),1))),
        calibration_bins=calibration_bins(y,p),
        independent_poisson_score_log_loss=float(-np.mean(
            poisson.logpmf(holdout.home_goals, rates[0]) + poisson.logpmf(holdout.away_goals, rates[1]))),
        evaluation_calibration_folds=[dict(fit_through=str(prior.iloc[t].match_date.max()),
                                            calibrate_from=str(prior.iloc[c].match_date.min()),
                                            calibrate_through=str(prior.iloc[c].match_date.max()),
                                            fit_rows=len(t), calibration_rows=len(c))
                                      for t,c in chronological_folds(prior)],
        observed_xg_sides=int(completed[["home_xg","away_xg"]].notna().sum().sum()),
        production_matches=len(completed), production_through=str(completed.match_date.max()),
        matches_by_season={str(k):int(n) for k,n in completed.season.value_counts().sort_index().items()})
    bundle = fit(completed)
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    # Inherit normal directory ACLs on Windows for artifacts shared with Flask.
    work = output / f".train-{uuid4().hex}"
    work.mkdir()
    try:
        joblib.dump(bundle, work/"match_models.joblib", compress=3)
        (work/"evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        for name in ("match_models.joblib", "evaluation.json"):
            os.replace(work/name, output/name)
    finally:
        shutil.rmtree(work)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--output", type=Path, default=ROOT/"artifacts")
    args = parser.parse_args()
    report = train(args.db, args.output)
    print(f"Evaluated {report['held_out_matches']} matches: {report['classifier']}")
    print(f"Saved production models and evaluation to {args.output}")
