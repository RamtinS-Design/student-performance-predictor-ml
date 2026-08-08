# Student Performance Predictor Using Machine Learning

A Machine Learning Code To Predict The Student's Fail or Pass Situation.

---

## About This Project

- **Dataset description and class balance check.**
- **Seven visualizations**, each with a short interpretation: a histogram of `G3`, pass/fail counts and proportions, an absences boxplot by outcome, a correlation heatmap, a `G1` vs `G2` scatter plot, and a pairplot of the key academic features.
- **Preprocessing**: binary columns are label-encoded, the four nominal columns (`Mjob`, `Fjob`, `reason`, `guardian`) are one-hot encoded with `drop_first=True`, the train/test split (80/20, stratified) happens before scaling or feature selection to avoid leakage, features are standardized, and `SelectKBest` with an F-test narrows down the feature set.
- **Five classifiers**: Logistic Regression, Decision Tree (max depth 5), Random Forest (200 trees, max depth 6), KNN (k = 9), and SVM with an RBF kernel.
- **Evaluation**: confusion matrices, ROC curves, and a metrics comparison table.
- **Prediction on new data**: a `predict_student()` function that runs a raw student record through the same encoding/scaling/selection pipeline used in training, plus an `ipywidgets` form for entering a student's details and getting a live prediction.
- **Discussion**: best/worst model, why performance differs across models, challenges (near-leakage from `G1`/`G2`, small dataset, class imbalance), and possible improvements.

## Dataset

UCI Student Performance dataset (Cortez & Silva, 2008), mathematics course (`student-mat.csv`): 395 students across two Portuguese schools, 33 columns covering demographics, family background, lifestyle, and three period grades — `G1`, `G2`, `G3`, each on a 0–20 scale.

The target, `Pass`, is derived from the final grade: 1 if `G3 >= 10`, else 0. Once `Pass` is created, `G3` is dropped from the feature set so the model never sees the value it's predicting. No missing values or duplicate rows.

265 students (67.1%) pass and 130 (32.9%) fail — a moderate enough imbalance that accuracy alone is a poor judge of model quality, which is why precision, recall, F1, and AUC are all reported below.

## Results 

| Model | Accuracy | Precision | Recall | F1-score | AUC |
|---|---|---|---|---|---|
| Random Forest | 0.899 | 0.959 | 0.887 | 0.922 | 0.957 |
| Decision Tree | 0.886 | 0.940 | 0.887 | 0.913 | 0.921 |
| SVM | 0.886 | 0.940 | 0.887 | 0.913 | 0.946 |
| Logistic Regression | 0.873 | 0.939 | 0.868 | 0.902 | 0.962 |
| KNN | 0.848 | 0.847 | 0.943 | 0.893 | 0.898 |

Random Forest leads on accuracy, precision, and F1. Logistic Regression posts the best AUC (0.962) despite a lower raw accuracy — its probability estimates rank students more reliably than a single 0.5-threshold call gives it credit for. KNN is the weakest model overall but has the highest recall (94.3%), missing the fewest at-risk students at the cost of more false positives.

## Limitations and next steps

- `G1` and `G2` are prior grades in the same course as the target, so they're strong predictors almost by construction — a school would likely already flag a struggling student from `G1` alone. A stricter early-warning setup would drop `G2` (or both) and rely on demographic/behavioral features only, at a real cost to accuracy.
- 395 students total, with a 79-student test split, is small enough that a different random split could shuffle the model rankings.
- Worth trying: k-fold cross-validation for steadier estimates, `GridSearchCV` for real hyperparameter tuning, combining with the Portuguese-course dataset (`student-por.csv`) for more data, a `G1`→`G2` trend feature, and boosting methods like XGBoost or LightGBM.

## Author

Made by (RamtinS-Design)
