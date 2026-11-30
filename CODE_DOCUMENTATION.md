
# Code Documentation

## Class Descriptions

Our project uses three machine learning classes from the
scikit-learn library to predict whether a car crash will
be fatal or non-fatal.

### RandomForestClassifier

This class creates 100 decision trees that work together
to predict the outcome of a crash. It also allows us to
identify which crash factors are most important when
making predictions.

### LogisticRegression

This class assigns weights to different crash factors to
estimate the probability of a fatal crash. The maximum
number of iterations is set to 2,000 to allow the model
enough time to converge.

### GradientBoostingClassifier

This class creates 100 decision trees, with each new tree
attempting to correct errors made by previous trees.
The learning rate is set to 0.1, and the maximum tree
depth is set to 3.

## Major Functions and Methods

| Function | Description |
|---|---|
| `pd.read_parquet()` | Loads the cleaned crash dataset from AWS S3. |
| `sample()` | Reduces the number of non-fatal crashes to help address class imbalance. |
| `train_test_split()` | Splits the dataset into 80% training data and 20% testing data. |
| `fillna()` | Replaces missing values in the dataset. |
| `pd.get_dummies()` | Converts categorical variables into numerical values. |
| `align()` | Ensures training and testing data contain matching feature columns. |
| `fit()` | Trains each machine learning model using the training data. |
| `predict()` | Predicts whether a crash is fatal (1) or non-fatal (0). |
| `predict_proba()` | Returns the estimated probability of each crash outcome. |
| `confusion_matrix()` | Displays correct and incorrect classifications. |
| `classification_report()` | Displays precision, recall, and F1 scores. |
| `accuracy_score()` | Calculates the percentage of correct predictions. |
| `precision_score()` | Calculates how many predicted fatal crashes were actually fatal. |
| `recall_score()` | Calculates how many actual fatal crashes were correctly identified. |
| `f1_score()` | Measures the balance between precision and recall. |
| `groupby()` | Groups crash records by specific factors to calculate fatality rates. |

## Helper Functions

### get_original_feature(feature)

This function takes an encoded feature name and returns
its original feature name. This allows us to group
related categorical variables together when calculating
feature importance across all three models.

### Docstring

```python
def get_original_feature(feature):
    """Return the original name of an encoded feature.

    Parameters
    ----------
    feature : str
        The name of an encoded crash feature.

    Returns
    -------
    str
        The original feature name, or the input name
        if no matching feature is found.

    Examples
    --------
    >>> get_original_feature("weather_condition_CLEAR")
    'weather_condition'

    >>> get_original_feature("lighting_condition_DARKNESS")
    'lighting_condition'
    """
```

## Model Interpretation

Feature importance values and logistic regression
coefficients are normalized and averaged across all
three models to identify the most influential crash
factors.

The project also calculates historical fatal crash rates
and risk ratios using the original dataset.

Hypothetical crashes can be created to test how each
model responds to different crash conditions. Since
non-fatal crashes are undersampled during data
preparation, predicted probabilities should be interpreted
as model risk scores rather than actual fatality rates.
