# claim-frequency

![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

How many claims will a motor policy have in a year? This repo compares the model insurers have
used for decades, a Poisson GLM, with gradient boosting on 678,013 French motor policies, and
checks whether the better score survives a rule a pricing team would insist on.

## Results

Test set: 135,827 policies with 7,187 claims, none of which shares its rating factors with a
training policy.

| Model | Poisson deviance | Gini | Predicted / actual claims |
| --- | --- | --- | --- |
| Portfolio average | 0.62258 | 0.0000 | 1.0058 |
| Poisson GLM | 0.59014 | 0.2849 | 1.0063 |
| Gradient boosting, bonus-malus may only raise the price | 0.57385 | 0.3237 | 1.0064 |
| Gradient boosting, no constraint | 0.57033 | 0.3368 | 1.0069 |

Lower deviance is better, higher Gini is better.

- **Boosting beats the GLM.** The gap in deviance is 0.0198, with a 95% interval of 0.01769 to
  0.02214 (bootstrap over risks).
- **The constraint has a price.** Forcing frequency to never fall as the bonus-malus score rises
  costs 0.0035 in deviance, interval 0.00274 to 0.00420. I would still ship the constrained model:
  a customer whose record gets worse should not get a cheaper quote, and that is hard to defend to
  a regulator.
- **Both gaps hold on other splits.** Over three random splits the GLM trails boosting by 0.0198 to
  0.0206, and the constraint costs 0.0025 to 0.0035. The smallest cost lies below the interval
  above, which knows about the luck of one test set but not about the luck of one training set.
- **The total is right for every model**, within 0.7%. A model can rank customers well and still
  collect too little premium, so this is checked separately.

Calibration of the constrained model, in ten bands of equal exposure:

| Band | Predicted claims per year | Observed |
| --- | --- | --- |
| 1 (safest) | 0.0391 | 0.0400 |
| 5 | 0.0767 | 0.0737 |
| 9 | 0.1332 | 0.1261 |
| 10 (riskiest) | 0.2989 | 0.3011 |

All ten are in [`reports/calibration_group.csv`](reports/calibration_group.csv).

## The leak I expected and did not find

The file has no customer id, but many rows agree on all nine rating factors, population density
included. They are most likely the same car and driver in different periods. With a plain random
split, 32.65% of the test rows have such a twin in the training data, so I expected the random
split to flatter the boosted model.

It barely does. The unconstrained model scores 0.56999 on the random split and 0.57033 on the
grouped one, and the average model, which cannot memorise anything, moves by more than that
(0.62194 against 0.62258). With at least 300 policies per leaf there is little room to memorise a
single driver. The grouped split stays as the default because it costs nothing, and a more flexible
model could exploit the twins.

## Usage

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

claimfreq download                   # 7.5 MB from OpenML, checksum verified
claimfreq compare --split group      # the table above, a few minutes on a laptop
claimfreq compare --split random
claimfreq repeat                     # the gaps on three splits, each as long as compare
claimfreq train --model glm --relativities reports/relativities.csv
claimfreq train --model gbm-monotone --out models/model.joblib
claimfreq predict new_policies.csv --model models/model.joblib
pytest                               # synthetic data, no download
```

`predict` needs the nine rating factors as columns and stops with the name of the column and the
numbers of the rows if one is missing, empty or, for the numeric ones, not a number. It also refuses
a driver under 18 or over 120, so a year of birth in place of an age, a vehicle under 0 or over 150
years and a bonus-malus score outside the 50 to 350 of the French rules.

A brand, region or fuel type that was not in the training data is still priced, with a warning that
names it. So is a number outside the range of the training data, such as a `VehPower` of 90: the
file has French tax classes from 4 to 15, not horsepower. A vehicle above 20 years, a driver above
90 and a score above 150 are priced like 20, 90 and 150, the caps used in training, and a warning
says so.

Files saved by Excel can be used as they are, also with semicolons and a decimal comma. In such a
file a density of `1.000` is refused, since it can mean a thousand or one. Rows with nothing in
them, which Excel tends to leave at the end, are skipped. Other columns, such as a policy number,
are printed as they came.

## How it works

| Module | Responsibility |
| --- | --- |
| `data.py` | Download with checksum, caps on impossible values, risk groups, both splits |
| `models.py` | Average, GLM, and gradient boosting with and without the constraint |
| `metrics.py` | Exposure-weighted deviance, Gini, balance, calibration bands, paired bootstrap |
| `compare.py` | Fits everything on one split, or on several, and collects the scores |

- **Exposure is a weight.** Most policies are in the file for only part of a year. Models are fitted
  on claims per year and weighted by exposure, which for a Poisson model with a log link gives the
  same estimates as an exposure offset.
- **The number of trees is chosen inside the training data**, on a validation part that shares no
  risk with the rest. The test set is scored once.
- **Tied predictions count as one block in the Gini.** My first version sorted them in file order
  and gave the average model a Gini of -0.31 instead of 0, because the file lists policies with
  claims first. There is a test for it now.
- **The GLM can be read as a tariff.** [`reports/relativities.csv`](reports/relativities.csv) has the
  base rate, 0.021214 claims a year, and the multiplier for every level. Cars in their first year
  come out at 2.8204 times the base rate, all else equal, which I would check with the business
  before using. The table is enough to price a policy by hand. For a two-year-old car of power 5,
  brand B12 and regular fuel, with a driver of 40 at bonus-malus 50, in area D of region R82 at a
  density of 1,000:

  ```
  0.021214 x 0.8785 x 1.085 x 1.1346 x 1.034 x 0.8633 x 9.0857^(50/100) x 1.0353 x 1.0981 x 1.0345^ln(1000)
  = 0.0887 claims a year, which is also what `predict` prints
  ```

## Limits

- Frequency only. A premium also needs the cost per claim.
- One portfolio from one country, and the file does not say which years it covers, so there is no
  test on a later period. That is the first thing I would want before using any of this.
- Claims are capped at 4 per policy and exposure at one year. This affects 9 and 1,224 rows.
- The tables are one split with one seed, and the intervals cover sampling of the test set only. The
  three splits in [`reports/repeats_group.json`](reports/repeats_group.json) are cut from the same
  portfolio, so they say nothing about another one.
- Hyperparameters other than the number of trees were set once and not tuned.

## Data

freMTPL2freq, from the R package CASdatasets, downloaded from
[OpenML](https://www.openml.org/d/41214). The data is not part of this repo.

## License

MIT
