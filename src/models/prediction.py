"""Inference from the saved classifier and the two Poisson goal models."""
import numpy as np
from scipy.stats import poisson

from src.features.engineering import FEATURES

OUTCOMES = ("home", "draw", "away")


def score_distribution(home_rate, away_rate, probabilities):
    """Finite Poisson score grid with exactly the calibrated W/D/L masses."""
    limit = int(max(5, poisson.ppf(1-1e-12, max(home_rate, away_rate))))
    goals = np.arange(limit+1)
    joint = np.outer(poisson.pmf(goals, home_rate), poisson.pmf(goals, away_rate))
    diff = goals[:, None] - goals
    zone = np.where(diff > 0, 0, np.where(diff == 0, 1, 2))
    mass = np.bincount(zone.ravel(), weights=joint.ravel(), minlength=3)
    return joint * (probabilities / mass)[zone]


def predict_match(bundle, row):
    frame = row[FEATURES]
    if len(frame) != 1:
        raise ValueError("Supply exactly one pre-match feature row")
    p = bundle["classifier"].predict_proba(frame)[0]
    h, a = [float(model.predict(frame)[0]) for model in bundle["goals"]]
    # Conditional score distributions retain their Poisson shape within each
    # outcome, with outcome totals supplied by the calibrated classifier.
    scores = score_distribution(h, a, p)
    best = np.unravel_index(np.argsort(-scores, axis=None)[:5], scores.shape)
    return {"probabilities": dict(zip(OUTCOMES, map(float,p))),
            "poisson_goal_means": {"home": h, "away": a},
            "scorelines": [dict(home=int(i), away=int(j), probability=float(scores[i,j])) for i,j in zip(*best)]}
