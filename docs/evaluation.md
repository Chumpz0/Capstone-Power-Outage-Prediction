# Model selection and evaluation

The project selected a 19-feature gradient boosting model to estimate whether at least 5% of a county's customers would be without power during the 24 hours starting at its first storm-report hour. On the frozen 2025 test, the model identified **393 more positive county-episodes than the benchmark** when each flagged its highest-risk 10%. [Dataset and target definition](dataset.md)

## Training and model selection

We trained on **208,482 county-episodes from 2017-2023** and compared candidates on **31,064 rows from 2024**. The benchmark combines the historical outage rate for the storm family with the county's outage history. To pass, a model had to rank outages better (higher average precision, or AP), estimate probabilities at least as accurately (equal or lower Brier score), and capture at least as many outages in the highest-risk tenth (equal or higher recall).

| 2024 development result | Average precision | Brier score | Recall in top 10% |
| --- | ---: | ---: | ---: |
| Storm-family and county-history benchmark | 0.4691 | 0.11156 | 32.58% |
| Logistic regression | 0.3636 | 0.12542 | 24.24% |
| Initial gradient boosting | 0.5880 | 0.09885 | 40.10% |
| Tuned gradient boosting | 0.5904 | 0.09825 | 39.94% |

**Why boosting and these features?** With boosting settings held fixed, four timing and pre-storm inputs gave AP of 0.3994. Adding storm-family counts raised AP to 0.5141. Adding county history alone raised it to 0.4949. Combining both groups produced the strongest ranking (0.5880), so all 19 inputs went forward to tuning. [Model-fitting code](../outage_prediction/train.py) · [Feature comparisons and baseline results](../notebooks/03_modeling.ipynb)

## Tuning and year-by-year validation

We ran two searches with 12 sampled configurations each. The first selected boosting settings by 2024 AP. The second used nested cross-validation within 2017-2023: it tuned on earlier years, then tested the selection procedure on 2021, 2022 and 2023 in turn. Each fold rebuilt county histories from its training data and excluded training rows that shared storm episodes with the held-out year. [Nested training code](../outage_prediction/nested_cv.py) · [Trial scores](../reports/optimization/2026-11-24/hyperparameter_trials.csv)

The model passed all three benchmark criteria in each held-out year. Across the 93,160 pooled predictions, AP was **0.5222** versus **0.3973** for the benchmark. The final search across the training years selected the same settings as the direct 2024 search: **300 trees, learning rate 0.2, maximum depth 2**. Tuning slightly improved 2024 AP and Brier, while top-10% recall dipped from 40.10% to 39.94%. The final base model was fitted on 2017-2023. [Fold-by-fold benchmark results](../reports/optimization/2026-11-24/reference-comparison/reference_comparison.csv) · [Selected settings and validation results](../reports/optimization/2026-11-24/results.json)

## Calibration on 2024 probabilities

With the base model fixed, we fitted a sigmoid calibrator on 19,864 January-June rows after removing 26 rows that shared storm episodes with July-December. On the 11,174 July-December rows, calibration lowered Brier from **0.104849 to 0.104482**. AP stayed at **0.6474** and top-10% recall stayed at **38.87%**. This met the calibration rule, so we froze the fitted calibrator for 2025. These figures cover the second half of 2024 only. [Calibration code](../outage_prediction/final_evaluation.py) · [Raw and calibrated scores](../reports/final_evaluation/2026-11-25/calibration_selection.json)

## Frozen 2025 evaluation protocol

We froze both predictors and their 2025 probabilities before opening the test labels. Scoring matched every prediction to its county and storm episode. The test contained **32,098 rows**, including **4,961 positives**, across **7,866 storm episodes**. Model, feature and calibration selection ended before this step. [Scoring code](../outage_prediction/final_evaluation.py) · [Metric definitions](../outage_prediction/evaluation.py) · [Reproduction commands](setup-and-run.md#frozen-2025-evaluation)

## Final 2025 results: 2026-11-25

| Held-out metric | Frozen model | Benchmark |
| --- | ---: | ---: |
| Average precision | **0.5256** | 0.3990 |
| Brier score | **0.09962** | 0.11152 |
| Recall in top 10% | **38.22%** | 30.30% |
| Positive county-episodes among 3,210 flagged | **1,896** | 1,503 |

The model passed all three criteria. Its AP gain was **0.1266** (95% interval **0.1104-0.1433**, from 1,000 paired resamples of whole storm episodes). That interval measures uncertainty for the frozen predictions. Mean predicted risk exceeded the observed outage rate by **0.61 percentage points**. [Final metrics and counts](../reports/final_evaluation/2026-11-25/results.json) · [Calibration by risk group](../reports/final_evaluation/2026-11-25/calibration_deciles.csv)

These results describe retrospective prioritization. Some storm reports arrive after the first report hour, county histories use retrospective training priors, and outage observation coverage varies. A live forecasting evaluation would need inputs available at prediction time and a new holdout. [Dataset limitations](dataset.md)
