# Storm-to-Outage

DSCI 4350 capstone | Georgia State University | Fall 2026

Storm-to-Outage estimates the probability that at least **5% of a county's customers are without power** during the 24 hourly bins beginning with its first storm report. The analysis is retrospective because some storm reports used by the model arrive later in the episode.

The model trained on 2017-2023 data, used 2024 for development and calibration, and achieved **0.526 average precision** on the frozen 2025 test set. The storm-family and county-history benchmark scored **0.399**. [Final evaluation results](docs/evaluation.md#final-2025-results-2026-11-25)

## Start here

- **[Project walkthrough](notebooks/00_project_walkthrough.ipynb)** - Follow the data audit, exploration, model selection and evaluation in one notebook with saved outputs.
- **[Set up and run the project](docs/setup-and-run.md)** - Install the environment, check it with synthetic data, run the notebook on authorized data, or launch the dashboard.
- **[Hosted dashboard](https://capstone-power-outage-prediction-9q3nw6yrh2css7kf5yjlet.streamlit.app/)** - Explore the evaluation and county-prioritization example.

## Project outline

| Stage | What the code does | Implementation |
| --- | --- | --- |
| Prepare data | Align storm reports and hourly county outages, then build one row per county and storm episode with its features and 5% outage label. | [Data preparation](outage_prediction/dataset.py) · [Features and labels](outage_prediction/features.py) |
| Explore patterns | Audit coverage and missing values, summarize outage rates, and plot how storm and county features relate to outages. | [Analysis](outage_prediction/analysis.py) · [Plots](outage_prediction/plots.py) |
| Train and select | Fit logistic regression and gradient boosting models, then select boosting settings with expanding-year cross-validation. | [Model fitting](outage_prediction/train.py) · [Nested cross-validation](outage_prediction/nested_cv.py) |
| Evaluate | Compare predictions with the storm-family and county-history benchmark, freeze the calibrated predictor, and score the 2025 holdout. | [Benchmark and metrics](outage_prediction/evaluation.py) · [Frozen evaluation](outage_prediction/final_evaluation.py) |
| Display results | Show the published evaluation and rank counties by supplied outage probabilities. | [Streamlit app](deployment/app.py) |

For the research details, see the [dataset guide](docs/dataset.md), [exploratory analysis report](reports/eda_report.md) and [evaluation protocol](docs/evaluation.md).
