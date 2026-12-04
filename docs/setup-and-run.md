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

<details>
<summary>Reproduce the final evaluation with authorized holdout access</summary>

Point `$run` to the original saved nested run and `$frozen` to a new output directory. Run the commands in order.

```powershell
$run = "models/nested-20261124-215019"
$frozen = "models/final-frozen-1"
python -m outage_prediction.final_evaluation freeze --run-dir $run --offline --output-dir $frozen
python -m outage_prediction.final_evaluation benchmark --frozen-dir $frozen --offline --output-dir models/final-benchmark-1
python -m outage_prediction.final_evaluation score --frozen-dir $frozen --allow-holdout --offline --output-dir models/final-test-1
```

</details>
