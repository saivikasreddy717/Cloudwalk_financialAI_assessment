# Cloudwalk Financial AI Assessment

This repository contains a cohort-level ROI prediction solution developed as part of a financial AI assessment. The analysis, feature engineering, modeling code and supporting notebooks are included in the `src/` folder.

## Summary

The project focuses on direct cohort-level modeling for predicting ROI at a fixed horizon (default 180 days) using cohort composition and early behavioral features. A small-sample, Leave-One-Out cross-validation (LOO-CV) approach is used for evaluation, and conformal prediction intervals are provided to quantify uncertainty.

Key artifacts:
- `src/model_implementation.py` — main modeling implementation (CohortROIPredictor) and a runnable `main()` demonstrating workflow
- `src/cohort_features_and_target.csv` — engineered cohort-level features and the ROI target used by the model
- Notebooks in `src/` — exploratory data analysis, feature engineering, and modeling notebooks (`EDA_notebook.ipynb`, `Feature_Engineering_Notebook.ipynb`, `Modeling_notebook.ipynb`)
- `src/Final_report.pdf` — final report for the assessment

## Repository structure

```
Cloudwalk_financialAI_assessment/
├─ README.md                # (this file)
├─ requirements.txt         # minimal Python dependencies
├─ src/
│  ├─ model_implementation.py
│  ├─ cohort_features_and_target.csv
│  ├─ EDA_notebook.ipynb
│  ├─ Feature_Engineering_Notebook.ipynb
│  ├─ Modeling_notebook.ipynb
│  └─ Final_report.pdf
```

## Requirements

This project uses Python 3.8+ and the following packages (install via pip):

```
pandas
numpy
scikit-learn
xgboost

# Optional (for working with notebooks/pdf):
jupyter
matplotlib
seaborn
```

A minimal `requirements.txt` is included in the repository root.

## Quick setup (PowerShell)

1. Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Run the model script (from repository root):

```powershell
python src\model_implementation.py
```

Notes:
- The script expects `src/cohort_features_and_target.csv` to be present and contain a target ROI column such as `roi_at_horizon`, `roi`, or similar. The loader tries to auto-detect common column names.
- If you run into missing-package errors, install the missing package with `pip install <package>`.

## What the script does

- Loads cohort-level engineered features from `src/cohort_features_and_target.csv`.
- Adds a few interaction/derived features (e.g., `size_x_avgrate`, `size_x_avgamt`, `size_x_pctactive`, `amt_per_loan`, `size_efficiency`).
- Evaluates candidate models (Random Forest, XGBoost, Ridge) using Leave-One-Out CV and selects the best model by MAE.
- Trains the selected model on the full dataset and prints CV metrics.
- Generates conformal prediction intervals for uncertainty quantification.
- Prints feature importances (if available for the chosen model).

## Notebooks and report

- Use the notebooks in `src/` for step-by-step EDA, feature engineering, and modeling experiments.
- `src/Final_report.pdf` contains the written report and conclusions from the assessment.

## Suggestions / Next steps

- Add a `requirements.lock` or pin package versions for reproducibility.
- Add unit tests for small pieces of `model_implementation.py` (data loader, feature creation, and prediction interval logic).
- Provide an example `cohort_features_and_target.csv` with a few synthetic rows for quick smoke-testing.

## License & Contact

This repository is provided by the assessment author. For questions about the implementation, contact the project owner.
