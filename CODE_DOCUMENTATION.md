
# Code Documentation

## Overview

The `chicago_fatal_crash_final.ipynb` notebook contains
the code used to clean, analyze, train, and evaluate
machine learning models for Chicago traffic crashes.

The notebook uses pandas, NumPy, Matplotlib, and
scikit-learn to process data, visualize crash patterns,
and identify factors associated with fatal crashes.

## Class Descriptions

This project uses existing classes from scikit-learn
rather than creating custom Python classes.

### Machine Learning Classes

| Class | Description |
|---|---|
| `DummyClassifier` | Provides a baseline for comparing model performance. |
| `LogisticRegression` | Uses input features to calculate a classification score for fatal crashes. |
| `DecisionTreeClassifier` | Creates decision rules by splitting data based on crash characteristics. |
| `RandomForestClassifier` | Combines multiple decision trees to improve prediction performance. |
| `HistGradientBoostingClassifier` | Builds trees sequentially to improve predictions by correcting previous errors. |

### Preprocessing and Training Classes

| Class | Description |
|---|---|
| `Pipeline` | Combines preprocessing and model training into one workflow. |
| `ColumnTransformer` | Applies different preprocessing methods to numerical and categorical columns. |
| `SimpleImputer` | Replaces missing numerical values using the median and adds missing-value indicators. |
| `OneHotEncoder` | Converts categorical variables into binary features and groups rare categories. |
| `OrdinalEncoder` | Converts categorical variables into integer codes. |
| `StandardScaler` | Standardizes numerical features for Logistic Regression. |
| `StratifiedKFold` | Creates cross-validation folds that preserve the proportion of fatal crashes. |
| `RandomizedSearchCV` | Tests different hyperparameter combinations to improve model performance. |
| `PartialDependenceDisplay` | Visualizes how changes in selected features affect model predictions. |

## Major Functions

| Function | Description |
|---|---|
| `pd.read_parquet()` | Loads the cleaned crash dataset. |
| `train_test_split()` | Separates the dataset into training and testing sets while preserving class proportions. |
| `fit()` | Trains preprocessing steps and machine learning models. |
| `predict_proba()` | Generates classification scores for crash records. |
| `cross_validate()` | Evaluates model performance across multiple validation folds. |
| `cross_val_predict()` | Generates out-of-fold predictions used to select the decision threshold. |
| `average_precision_score()` | Measures average precision for the rare fatal crash class. |
| `roc_auc_score()` | Measures the model's ability to distinguish fatal and non-fatal crashes. |
| `precision_recall_curve()` | Calculates precision and recall across different thresholds. |
| `precision_score()` | Measures the proportion of flagged crashes that are actually fatal. |
| `recall_score()` | Measures the proportion of fatal crashes correctly identified. |
| `f1_score()` | Measures the balance between precision and recall. |
| `fbeta_score()` | Calculates the F2 score, placing greater importance on recall. |
| `confusion_matrix()` | Displays correct and incorrect classifications. |
| `permutation_importance()` | Measures how much model performance decreases when a feature is shuffled. |
| `joblib.dump()` | Saves the trained model, preprocessing pipeline, threshold, and supporting information. |

## Custom Helper Functions

The following functions were created specifically
for this project.

| Function | Description |
|---|---|
| `legend_below(ax, handles=None, ncol=2)` | Places chart legends below visualizations. |
| `as_category(s)` | Converts categorical values to strings and labels missing values as UNKNOWN. |
| `to_flag(s)` | Converts different true/false formats into Boolean values. |
| `fatal_rate_by(col, min_n=500, data=None)` | Calculates crash counts, fatal counts, and fatality rates by category. |
| `barh_rates(ax, t, title, top=None, maxlen=34)` | Creates horizontal bar charts comparing fatality rates. |
| `null_out(col, mask, rule)` | Replaces invalid values with missing values and records the changes. |
| `add_engineered(frame)` | Creates the late-night crash feature from the crash hour. |
| `onehot_preprocessor(scale)` | Builds the preprocessing pipeline for Logistic Regression, Decision Tree, and Random Forest. |
| `ordinal_preprocessor()` | Builds the preprocessing pipeline for Histogram Gradient Boosting. |
| `tune(name, pipe, grid, n_jobs)` | Performs hyperparameter tuning and stores the best model settings. |
| `raw_feature(encoded_name)` | Converts encoded feature names back to their original names. |
| `subgroup_row(label, mask)` | Calculates model performance for specific groups of crashes. |
| `predict_risk(**overrides)` | Generates a risk score for a hypothetical crash scenario. |

## Docstring Example

Docstrings are included directly inside the custom
functions to explain their purpose and behavior.

The following example comes from the notebook's
`predict_risk()` function.

```python
def predict_risk(**overrides):
    """Score one hypothetical crash with the final model.

    Starts from the most common value of every feature
    in the training data, applies `overrides`
    (e.g. lighting_condition="DARKNESS",
    any_pedestrian=1), and recomputes engineered features.

    Returns:
        dict with the raw model score, its percentile
        among real test crashes, its multiple of the
        average crash's score, and whether it passes
        the chosen THRESHOLD.
    """
```

This function uses typical training data values as a
starting point, using modes for categorical features
and medians for numerical features. Users can override
these values to create different crash scenarios.

The function returns four values:

- `score`: The model's raw risk score.
- `percentile`: The scenario's ranking compared with
  crashes in the testing dataset.
- `x_average_crash`: The score relative to the average
  test crash score.
- `flagged`: Whether the score exceeds the selected
  decision threshold.

## How the Code Works

The notebook first loads the cleaned crash dataset
from a local Parquet file or AWS S3. Exploratory data
analysis is performed to identify patterns, missing
values, and relationships between crash characteristics
and fatality rates.

The data is then cleaned, and features that could
introduce data leakage are removed. The dataset is
separated into training and testing sets using an
80/20 stratified split.

Preprocessing pipelines handle missing values,
categorical encoding, and numerical scaling where
needed. Class weighting is used in the predictive
models to address the imbalance between fatal and
non-fatal crashes.

Each predictive model is tuned using randomized
hyperparameter search and three-fold stratified
cross-validation. The best model is selected based
on cross-validation average precision.

The decision threshold is selected using out-of-fold
training predictions and the F2 score. The final model
is evaluated on the testing dataset.

Permutation importance, partial dependence plots,
and subgroup analysis are used to better understand
the model's predictions and limitations.

Finally, the trained model and supporting information
are exported to `final_model.joblib` for future use.

## Model Limitations

Fatal crashes represent a very small percentage of
the dataset, making them difficult to predict.

The model's risk scores are not calibrated real-world
probabilities. They should be used to compare relative
risk and understand crash patterns rather than predict
whether a specific person will survive a crash.
