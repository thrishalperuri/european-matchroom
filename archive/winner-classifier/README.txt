Champions League winner classifier

Install Python 3.10+ and NumPy (python -m pip install numpy).
Run python winner.py predict to load model.json and rank all 36 entrants.
Run python winner.py train to reproduce the fitted weights and backtest.

The target is the actual champion. A conditional logistic regression learns
one set of weights across teams, normalizing their scores within each season.
Each training season has one positive label. The L2 penalty is fixed at 0.25.
After matchday five the model uses results, home/away and opponent context,
plus the preceding three seasons of knockout and title history. Current-season
knockout outcomes are used only as labels or as history for subsequent seasons.
Goals for and against are per match. The opponent points feature includes
the five games already played. Standardization is fitted on training rows.

The first three seasons supply history. The next twelve supply labels.
For each of the last five completed seasons, evaluation.json reports the pick
from a model trained entirely on previous seasons. Only two held-out seasons
used today's 36-team format. Probabilities are raw classifier outputs.

seasons.json includes the first five games per club, plus historical stage
membership and actual champions. Coverage is limited to consistent UCL
results. Event-level xG and domestic data are absent.

player_availability.json contains UEFA's 7 December 2026 pre-matchday-six
report for all 36 clubs, listing individual players reported out or doubtful.
An empty list means no absences were listed. Update the dated snapshot when
using a new report. The script reads the local file each time it runs.
https://www.uefa.com/uefachampionsleague/news/02ac-223fe667cad3-596597a381b6-1000/

The forecast shows both the matchday-five baseline and an injury scenario.
As an explicit modeling assumption, each reported injury multiplies a club's
unnormalized title weight by 0.97. A doubtful injury applies the square root
of that factor. The script then rescales all 36 weights to sum to one.
Suspensions, personal reasons, illness and unspecified absences are excluded.
The scenario gives each player equal weight and does not model recovery time.
The historical evaluation covers only the baseline. The injury factor has
not been estimated or validated on historical player availability.

Historical results, 2011/12 to 2025/26:
https://github.com/openfootball/champions-league
Current snapshot, matchdays 1-5 of 2026/27:
https://www.uefa.com/uefachampionsleague/news/02a8-2174c9e9019d-f909a77bd77a-1000--2026-27-champions-league-all-the-league-phase-fixtures-and-results/
