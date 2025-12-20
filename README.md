```markdown
# Credit Card Default Prediction - End-to-End ML Project Demo

## Overview
This repository contains a complete, reproducible machine learning pipeline for predicting credit card client defaults using the UCI Credit Card Default dataset (30,000 samples, 24 features).

The notebook demonstrates professional ML engineering practices on structured tabular data, including:
- Exploratory Data Analysis (EDA)
- Domain-inspired feature engineering
- Benchmarking multiple state-of-the-art models
- Hyperparameter tuning with stratified cross-validation
- Ensemble modeling
- Model evaluation and interpretability
- Saved reusable model

## Dataset
- Source: UCI Machine Learning Repository - Default of Credit Card Clients Dataset
- Task: Binary classification (default payment next month = 1 / 0)
- Class imbalance: ~22% defaults
- Features: Numerical and low-cardinality categorical (credit limit, repayment status, bill amounts, payment amounts, demographics)

## Key Results (Test Set Performance)

### Final Selected Model: Random Forest
| Metric       | Score   |
|--------------|---------|
| **Accuracy** | **0.7943** |
| Precision    | 0.5343  |
| Recall       | 0.5512  |
| **F1-Score** | **0.5426** |
| **AUC-ROC**  | **0.7873** |

### Validation Performance Summary (All Models)

| Model                  | Accuracy | Precision | Recall | F1-Score | AUC    |
|-----------------------|----------|-----------|--------|----------|--------|
| **Random Forest**     | 0.7943   | 0.5343    | 0.5512 | 0.5426   | 0.7873 |
| HistGradientBoosting  | 0.7630   | 0.4740    | 0.6461 | 0.5468   | 0.7900 |
| XGBoost               | 0.7623   | 0.4730    | 0.6461 | 0.5461   | 0.7870 |
| CatBoost              | 0.7663   | 0.4794    | 0.6476 | 0.5509   | 0.7873 |
| LightGBM              | 0.7557   | 0.4626    | 0.6431 | 0.5381   | 0.7873 |
| **Ensemble** (HGB + XGB + CatBoost) | 0.7663 | 0.4793 | 0.6461 | 0.5504 | **0.7896** |

> Note: Random Forest was selected as the final model based on balanced performance and high interpretability. The Ensemble achieved the highest AUC on validation.

## Project Structure
- `best_credit_default_model.ipynb`: Full end-to-end Jupyter/Colab notebook
- `best_credit_default_model_random_forest.joblib`: Trained and saved final model (load with `joblib.load()`)
- `requirements.txt` (generate with `pip freeze > requirements.txt` if needed locally)

## How to Run (Google Colab Recommended)
1. Open the notebook in [Google Colab](https://colab.research.google.com)
2. Run Cell 1 to install dependencies
3. Run Cell 2 to download the dataset via Kaggle API (upload your `kaggle.json`)
4. Execute all cells sequentially

The notebook is fully reproducible with fixed random seed (`SEED=42`).


## Dependencies
- Python 3.x
- pandas, numpy
- scikit-learn
- xgboost, lightgbm, catboost
- matplotlib, seaborn
- joblib

Install via:
```bash
pip install scikit-learn pandas numpy matplotlib seaborn xgboost lightgbm catboost joblib
```

## Notes
- All models use stratified train/validation/test split (80-10-10)
- Feature engineering includes safe ratios (utilization, pay-to-bill) with epsilon clipping
- Handles class imbalance via class weights where applicable
- Full reproducibility ensured with fixed seeds

This project serves as a professional template for tabular supervised learning tasks.
```
