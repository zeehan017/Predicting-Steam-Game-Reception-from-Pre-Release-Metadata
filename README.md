# Predicting-Steam-Game-Reception-from-Pre-Release-Metadata
Analyzing video game reviews with NLP and machine learning to predict star ratings and review helpfulness
# Steam Game Review Score Analysis

Can a game's Steam review score be predicted from information such as its price, genre, tags and release date? This project cleans a dataset of 1,000 Steam games, compares regression and classification models, and looks at how average scores have changed by quarter.

## Workflow

1. **Data audit and cleaning.** Removes games with no reviews, placeholder scores of 0, DLC/add-ons and missing dates (1,000 → 882 games).
2. **Exploratory analysis.** Score distributions, correlations, and scores by genre and release year.
3. **Feature engineering.** 98 features from price, discount, genre, frequent tags and release date. Review counts and peak players are excluded because they are only known after release.
4. **Regression.** Predicts `Review_Score_Pct`.
5. **Time series.** Forecasts the quarterly average score from 2015 Q1 to 2026 Q1.
6. **Classification.** Predicts whether a game scores 80% or higher.

## Results

The hold-out test uses the newest 20% of games, with the older 80% for training.

### Regression

| Model | Hold-out R² | RMSE | MAE | CV R² |
|---|---|---|---|---|
| Linear Regression | 0.247 | 12.12 | 8.63 | 0.120 |
| Ridge | 0.247 | 12.11 | 8.60 | 0.138 |
| Random Forest | 0.349 | 11.27 | 8.07 | 0.218 |
| Gradient Boosting | 0.347 | 11.28 | 8.30 | 0.211 |
| XGBoost | 0.343 | 11.31 | 8.29 | 0.232 |
| LightGBM | **0.384** | **10.95** | **7.99** | 0.223 |
| HistGradientBoosting | 0.367 | 11.10 | 8.23 | **0.235** |

### Classification (score ≥ 80%)

| Model | Accuracy | F1 | ROC AUC | CV ROC AUC |
|---|---|---|---|---|
| Logistic Regression | 0.718 | 0.813 | 0.694 | 0.656 |
| Random Forest | 0.746 | 0.845 | **0.796** | **0.702** |
| Gradient Boosting | 0.774 | 0.856 | 0.756 | 0.694 |
| XGBoost | 0.768 | 0.855 | 0.766 | 0.700 |
| LightGBM | **0.780** | **0.859** | 0.759 | 0.696 |
| HistGradientBoosting | 0.774 | 0.857 | 0.739 | 0.696 |

Always predicting the majority class gives 0.706 accuracy on the test set.

### Time series

Holt-Winters had the lowest RMSE (2.84), but no model achieved a positive R². The quarterly averages show little predictable trend.

## Key takeaways

- Cleaning and tag features improved on the original pipeline. For example, Gradient Boosting hold-out R² rose from 0.176 to 0.347.
- Game metadata explains only a limited part of the variation in review scores.
- The boosting models and Random Forest perform similarly, so there is no clear overall winner.

## Limitations

- The before and after results use different rows, so they are not a strictly like-for-like comparison.
- Steam tags may be added or changed after release, which could leak some information into the predictions.
- The dataset is small, and the last quarter (2026 Q1) is incomplete.

## How to run

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost lightgbm statsmodels jupyter
jupyter notebook Steam_Game_Review_Score_Pct_Over_Time.ipynb
```

The notebook needs `steam_games_2026.csv`.

- **Google Colab:** place the file in the top level of your Google Drive (`MyDrive`).
- **Local:** place it in the same folder as the notebook, and delete the first cell (the Google Drive mount).
