# Spam SMS Filter (Machine Learning Project)

## Overview
This project builds an end-to-end Machine Learning pipeline to classify SMS messages into **Spam** or **Ham (Normal)** using Natural Language Processing (NLP).

## Methodology & Pipeline
1. **Data Acquisition & EDA:** Visualized class distribution of normal vs. spam messages.
2. **Preprocessing:** Applied `TfidfVectorizer` (with English stop-words removal) and stratified train-test split to prevent data leakage.
3. **Model Selection:** Compared a baseline **Multinomial Naive Bayes** classifier against a complex **Random Forest** classifier.
4. **Hyperparameter Tuning:** Used `GridSearchCV` (3-fold cross-validation) to optimize `n_estimators` and `max_depth`.
5. **Evaluation:** Evaluated using Accuracy, F1-Score, Classification Report, and Confusion Matrix.

## Technologies Used
- Python, Pandas, NumPy, Scikit-Learn, Matplotlib, Seaborn
