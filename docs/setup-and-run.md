# Set up and run Storm-to-Outage

## 1. Install the project

Use PowerShell with Git and `uv` installed. If you already have the repository, open PowerShell in its root and skip the first two lines.

```powershell
git clone https://github.com/Chumpz0/Capstone-Power-Outage-Prediction.git
cd Capstone-Power-Outage-Prediction
uv venv .venv --python 3.14
uv pip install --python .venv/Scripts/python.exe -e .
.\.venv\Scripts\Activate.ps1
```

## 2. Choose a data source

- **Local files:** Place `train.parquet`, `validation.parquet`, and `test_features.parquet` in `data/processed/`. Keep the notebook's default `offline=True`.
- **Hugging Face:** With approved [dataset access](https://huggingface.co/datasets/DSCI-Capstone/county-outage-data), run `hf auth login` and set `ProjectPaths(offline=False)` in the notebook.

## 3. Run the walkthrough

Open the [walkthrough notebook](../notebooks/00_project_walkthrough.ipynb), select `.venv` as the Python kernel, and choose **Run All**. To view the saved outputs, just open the notebook.

## Optional commands

Run only the task you need. For commands with `--output-dir`, choose a new directory each time.

<details>
<summary>Check the installation with synthetic data</summary>

```powershell
python -m outage_prediction.train --smoke-test --output-dir models/smoke-1
```

</details>

<details>
<summary>Launch the dashboard</summary>

```powershell
uv pip install --python .venv/Scripts/python.exe -r deployment/requirements.txt
python -m streamlit run deployment/app.py
```

</details>

<details>
<summary>Train or tune a model</summary>

Train the selected boosting configuration:

```powershell
python -m outage_prediction.train boosting --n-estimators 300 --learning-rate 0.2 --max-depth 2 --offline --output-dir models/selected-1
```

For a parameter search, replace the three model settings with `--tune --n-trials 12`. Adjust `--n-trials` for the search budget. Omit `--offline` to allow authenticated remote reads.

</details>

<details>
<summary>Run nested cross-validation and compare with the benchmark</summary>

```powershell
python -m outage_prediction.nested_cv --offline --n-trials 12 --outer-folds 3 --inner-folds 3 --output-dir models/nested-1
python -m outage_prediction.compare_cv --offline --run-dir models/nested-1 --n-boot 1000 --output-dir reports/generated/nested-comparison-1
```

Adjust the trial, fold, and bootstrap counts as needed. Set `--run-dir` to the directory created by the first command.

</details>

## Frozen 2025 evaluation

The project completed its one authorized 2025 score on November 25, 2026. Use the [published aggregate results](evaluation.md#final-2025-results-2026-11-25) for that evaluation. Treat the original score directory’s row-level predictions file as sealed because that historical file contains outcomes.

For separately authorized work, the current freeze and score steps require local release files. Freeze verifies train, validation and test features against the processed `build.json` and checks the saved run’s development data hashes. Scoring additionally requires a label digest issued with that release and explicit holdout authorization. A feature-only release supports freezing predictions. The one-time scoring decision remains a project procedure.
