"""Direct, season-stratified Champions League title classifier. Python + NumPy."""
import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
FEATURES = ["points_per_game", "goals_for", "goals_against", "clean_sheet_rate",
            "away_goal_difference", "opponent_points_per_game", "prior_last16",
            "prior_quarterfinals", "prior_semifinals", "prior_finals",
            "prior_titles", "opponent_prior_quarterfinals"]
RIDGE = 0.25
# Scenario assumption: each confirmed injury multiplies the club's
# unnormalized title weight by 0.97. Doubtful players count half.
INJURY_FACTOR = 0.97


def snapshot(season, past):
    games = season["matches"]
    teams = sorted({club for _, h, a, _, _ in games for club in (h, a)})
    logs = {club: [] for club in teams}
    for round_no, h, a, x, y in games:
        if not 1 <= round_no <= 5:
            raise ValueError("Expected matchdays one to five only")
        logs[h].append((a, x, y, False))
        logs[a].append((h, y, x, True))
    assert all(len(log) == 5 for log in logs.values())
    points = {t: sum(3 if x > y else int(x == y) for _, x, y, _ in log)/5
              for t, log in logs.items()}
    recent = past[-3:]
    stages = ("last16", "quarter", "semi", "final")
    appearances = {stage: Counter(club for s in recent for club in set(s[stage]))
                   for stage in stages}
    titles = Counter(s["champion"] for s in recent)
    rows = []
    for t in teams:
        log = logs[t]
        away_differences = [x-y for _, x, y, away in log if away]
        rows.append([points[t], sum(x for _, x, _, _ in log)/5,
                     sum(y for _, _, y, _ in log)/5,
                     sum(y == 0 for _, _, y, _ in log)/5,
                     sum(away_differences)/len(away_differences) if away_differences else np.nan,
                     sum(points[o] for o, *_ in log)/5,
                     *[appearances[stage][t] for stage in stages], titles[t],
                     sum(appearances["quarter"][o] for o, *_ in log)/5])
    return teams, np.array(rows, dtype=float)


def probabilities(scores):
    exp = np.exp(scores - scores.max())
    return exp / exp.sum()


def fit(groups):
    all_rows = np.vstack([x for x, _ in groups])
    mean, scale = all_rows.mean(axis=0), all_rows.std(axis=0)
    scale[scale < 1e-8] = 1
    groups = [((x-mean)/scale, winner) for x, winner in groups]
    beta = np.zeros(len(FEATURES))
    def loss(b):
        total = 0.0
        for x, winner in groups:
            scores = x @ b
            total += np.logaddexp.reduce(scores - scores[winner])
        return total / len(groups) + RIDGE * (b @ b)/2
    for _ in range(75):
        grad = RIDGE * beta
        hessian = RIDGE * np.eye(len(beta))
        for x, winner in groups:
            p = probabilities(x @ beta)
            center = x - p @ x
            grad += (p @ x - x[winner])/len(groups)
            hessian += (center.T * p) @ center / len(groups)
        if np.linalg.norm(grad) < 1e-8:
            break
        step = np.linalg.solve(hessian, grad)
        rate = 1.0
        current_loss = loss(beta)
        while rate > 1e-8 and loss(beta-rate*step) > current_loss:
            rate /= 2
        beta -= rate * step
    return {"features": FEATURES, "mean": mean.tolist(), "scale": scale.tolist(),
            "coefficients": beta.tolist(), "ridge": RIDGE}


def predict(model, x):
    if model["features"] != FEATURES:
        raise ValueError("Feature schema differs from the trained model")
    return probabilities(((x-model["mean"])/model["scale"]) @ model["coefficients"])


def save(name, obj):
    (ROOT/name).write_text(json.dumps(obj, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")


def injury_forecast(clubs, baseline, report, year):
    if report["season_start"] != year or report["matchday"] != 6:
        raise ValueError("Expected a pre-matchday-six report for the forecast season")
    if set(report["clubs"]) != set(clubs):
        raise ValueError("The availability report must cover every club in the forecast")
    counts = []
    for club in clubs:
        statuses = Counter()
        seen = set()
        for row in report["clubs"][club]:
            player = row["player"]
            if player in seen or row["status"] not in ("out", "doubtful"):
                raise ValueError(f"Invalid availability entry for {player} at {club}")
            seen.add(player)
            if row["reason"] not in {"suspended", "personal reasons", "unspecified", "illness"}:
                statuses[row["status"]] += 1
        counts.append((statuses["out"], statuses["doubtful"]))
    weights = baseline * np.array([INJURY_FACTOR ** (out + doubtful / 2)
                                   for out, doubtful in counts])
    return weights / weights.sum(), counts


def run(mode):
    seasons = json.loads((ROOT.parents[1]/"seasons.json").read_text(encoding="utf-8"))
    history = seasons[:-1]
    if mode == "train":
        groups, folds = [], []
        for i, s in enumerate(history):
            if i < 3:  # Three complete seasons of prior knockout history.
                continue
            clubs, x = snapshot(s, history[i-3:i])
            y = clubs.index(s["champion"])
            if s["year"] >= 2021:
                p = predict(fit(groups), x)
                folds.append({"season_start":s["year"], "winner":clubs[y],
                              "pick":clubs[p.argmax()], "winner_probability":float(p[y]),
                              "winner_rank":int(1+(p>p[y]).sum()), "field":len(p)})
            groups.append((x,y))
        model = fit(groups)
        model.update(training_seasons=[s["year"] for s in history[3:]],
                     training_club_seasons=sum(len(x) for x,_ in groups))
        save("model.json",model)
        save("evaluation.json",{"seasons":folds,
             "top_pick_correct":sum(f["pick"]==f["winner"] for f in folds),
             "mean_title_log_loss":float(np.mean([-np.log(f["winner_probability"]) for f in folds])),
             "equal_chance_log_loss":float(np.mean([np.log(f["field"]) for f in folds]))})
    else:
        model=json.loads((ROOT/"model.json").read_text(encoding="utf-8"))
    clubs, x = snapshot(seasons[-1], history)
    baseline = predict(model,x)
    report = json.loads((ROOT/"player_availability.json").read_text(encoding="utf-8"))
    p, counts = injury_forecast(clubs, baseline, report, seasons[-1]["year"])
    assert np.isfinite(p).all() and np.isclose(p.sum(),1)
    ranking=[{"club":clubs[i], "title_probability":float(p[i]),
              "baseline_probability":float(baseline[i]), "injured_out":counts[i][0],
              "injured_doubtful":counts[i][1], "availability_as_of":report["as_of"],
              "adjustment":"injury_scenario"} for i in np.argsort(-p)]
    save("predictions.json",ranking)
    print(f"Injury scenario as of {report['as_of']} (assumed impact)")
    print(f"{'Club':25} {'Baseline':>9} {'Adjusted':>9} {'Out':>4} {'Doubtful':>9}")
    for row in ranking:
        print(f"{row['club']:25} {row['baseline_probability']:9.2%} "
              f"{row['title_probability']:9.2%} {row['injured_out']:4} {row['injured_doubtful']:9}")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["train","predict"],default="predict",nargs="?")
    run(parser.parse_args().mode)
