# Streamlit deployment bonus

## Purpose
Utility and emergency-management analysts can review the frozen retrospective evaluation and explore county prioritization using authorized precomputed probabilities. The dashboard is a read-only decision-support interface, not a real-time forecast.

## Run locally
From the repository root:
```sh
python -m pip install -r deployment/requirements.txt
python -m streamlit run deployment/app.py
```

## Streamlit Community Cloud
Authorize GitHub at https://share.streamlit.io/ and select this repository, branch `main`, entry point `deployment/app.py`. The adjacent requirements file supplies dashboard dependencies. Verify the deployed page and both tabs. Do not upload private datasets, secrets, or serialized models.

## Input contract
An authorized precomputed CSV may contain scenario, county, probability (numeric 0–1), one row per scenario/county. Use unambiguous county identifiers. No labels or private data are required. The included fictional example is explicitly labeled and is not a model prediction. The app does not verify the provenance of uploaded probabilities. Actual row-level final predictions are local and not distributed. No new 2025 holdout access or model selection is needed.

## Live demonstration
1. Open the published evaluation tab and explain AP, Brier score and recall at top 10%.
2. Switch to the county priority viewer. Identify fictional example values as synthetic, or upload authorized genuine precomputed predictions.
3. Select a scenario, change the number of counties to prioritize, and download the ranking.
4. Explain retrospective feature timing and data coverage limitations.

## Governance and maintenance
Review input provenance and redistribution rights before use. Monitor input schema, missing values, probability distributions, latency, calibration and ranking metrics on future independently labeled data. Maintain versioned model and dataset documentation; do not select thresholds or retrain using the frozen test. A live operational forecast requires a separate chronological forecast dataset and validation.

## Status
This is an aggregate evaluation and precomputed-prediction dashboard, not live model inference. The frozen predictor and authorized sample predictions are not included. Hosted application: https://capstone-power-outage-prediction-9q3nw6yrh2css7kf5yjlet.streamlit.app/

User-provided screenshots confirm both tabs render, published metrics match, and synthetic county rankings display correctly. Grouped chart rendering after merge, slider interaction, CSV upload/download, unauthenticated access and the live demonstration remain to be verified. Bonus eligibility is at the instructor's discretion.
