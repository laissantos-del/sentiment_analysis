# Sentiment Analysis with Ensemble Machine Learning

Two end-to-end sentiment-classification case studies comparing eight models — from a single decision stump up to a stacking ensemble — on datasets of very different difficulty. Same pipeline, same evaluation discipline, honest results on both.

| | [`imdb_sentiment.ipynb`](imdb_sentiment.ipynb) | [`financial_news_sentiment.ipynb`](financial_news_sentiment.ipynb) |
|---|---|---|
| **Task** | Binary (positive/negative) | 3-class (negative/neutral/positive) |
| **Data** | 50,000 IMDB movie reviews | Financial news sentences (imbalanced, neutral-heavy) |
| **Best model** | Stacking ensemble — **F1 0.908**, ROC-AUC 0.964 | Stacking ensemble — **F1 0.753** |
| **Baseline (LogReg)** | F1 0.906 | F1 0.723 |

## Pipeline

Both notebooks follow the same phases:

1. **Preprocessing** — cleaning, TF-IDF vectorization (tuned per dataset: movie reviews are long and noisy; financial sentences are short and professionally written)
2. **Models compared** — decision stump (weak learner), logistic regression (baseline), Naive Bayes, Linear SVC, Random Forest (bagging), AdaBoost and XGBoost (boosting), and a stacking ensemble on top of the base learners
3. **Evaluation** — accuracy, precision/recall, F1, ROC-AUC, per-class reports, and training-time comparison

## Findings worth noting

- **Ensembles win, but narrowly.** On IMDB the stacking ensemble beats plain logistic regression by only ~0.3 F1 points (0.908 vs 0.906) — a reminder that on clean, high-signal text data, a well-tuned linear baseline is very hard to beat.
- **Task difficulty dominates model choice.** The exact same model lineup drops ~15 F1 points moving from binary movie reviews to 3-class financial news. The financial dataset's class imbalance (neutral-heavy, few negatives) hurts most on negative recall — the class that matters most in finance.
- **Boosting underperformed bagging and linear models on both tasks** with TF-IDF features; AdaBoost in particular struggled (F1 0.79 IMDB, 0.58 financial).

## Run it

Both notebooks run top-to-bottom in Google Colab or Jupyter with scikit-learn and xgboost installed. Datasets are loaded within the notebooks.
