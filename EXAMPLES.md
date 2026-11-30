
# Project Examples

This document provides step-by-step examples of how to
install, run, train, evaluate, and use the Chicago Fatal
Crash Analysis project.

## Example 1: Installing the Project

Clone the GitHub repository using the following commands:

```bash
git clone https://github.com/ececkenrode/chicago-crash-analysis.git
cd chicago-crash-analysis
```

Install the required Python libraries:

```bash
pip install -r requirements.txt
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open `chicago_fatal_crash_final.ipynb`.

## Example 2: Loading the Dataset

Place the cleaned dataset, `clean_crashes.parquet`,
in the same directory as the notebook.

If the local dataset is unavailable, the notebook
attempts to download it from:

```text
s3://chitown-crashes-api/clean/crashes.parquet
```

Users with authorized AWS access can configure their
credentials using the AWS CLI:

```bash
aws configure
```

Run the data-loading cells to import the dataset.

AWS credentials should never be written directly into
the notebook or uploaded to GitHub.

## Example 3: Training the Models

Open the notebook and run all cells in order.

The notebook automatically:

1. Loads and explores the crash dataset.
2. Cleans the data and prepares the features.
3. Splits the data into 80% training and 20% testing.
4. Builds preprocessing pipelines.
5. Trains and tunes the classification models.
6. Selects the final model using cross-validation.
7. Selects a classification threshold.
8. Evaluates the final model on the testing dataset.

Training may take approximately 15–30 minutes,
depending on the computer.

For a faster demonstration, change the following
settings in the first code cell:

```python
TUNE_FRACTION = 0.25
PERM_MAX_ROWS = 50_000
```

Restart the kernel and run all cells again.

## Example 4: Making Predictions

After running the notebook through Section 5.6,
the `predict_risk()` function can be used to evaluate
hypothetical crash scenarios.

### Scenario A: Daytime Crash

```python
predict_risk(
    lighting_condition="DAYLIGHT",
    posted_speed_limit=25,
    crash_hour=12,
    any_pedestrian=0
)
```

This example represents a daytime crash on a road
with a lower posted speed limit and no pedestrian
involvement.

### Scenario B: Nighttime Pedestrian Crash

```python
predict_risk(
    lighting_condition="DARKNESS",
    posted_speed_limit=40,
    crash_hour=23,
    any_pedestrian=1
)
```

This example represents a nighttime crash involving
a pedestrian on a road with a higher speed limit.

### Understanding the Results

The function returns information about:

- The raw model risk score.
- The percentile compared with real test crashes.
- The score relative to the average crash score.
- Whether the scenario meets the selected risk threshold.

These scores allow users to compare different crash
scenarios. They should not be interpreted as actual
probabilities of death.

## Example 5: Evaluating Model Performance

Run the evaluation cells in Phase 5 of the notebook.

The notebook reports the following metrics:

- PR-AUC
- ROC-AUC
- Precision
- Recall
- F1 score
- F2 score
- Confusion matrix

Because fatal crashes are extremely rare, accuracy
alone is not a reliable measurement of performance.

Permutation importance and partial dependence plots
are also used to understand which crash characteristics
have the greatest influence on model predictions.

## Example 6: Saving and Loading the Model

After training and evaluation, the notebook exports
the final model to:

```text
final_model.joblib
```

The saved model bundle can be loaded using:

```python
import joblib

bundle = joblib.load("final_model.joblib")

print(bundle["model_name"])
print(bundle["threshold"])
print(bundle.keys())
```

This allows users to access the saved model and its
supporting information without retraining.

Only load model files from trusted sources.

## Troubleshooting

### Missing Python Libraries

If a ModuleNotFoundError occurs, reinstall the
required libraries:

```bash
pip install -r requirements.txt
```

Make sure Jupyter is using the same Python environment
where the libraries were installed.

### Dataset Not Found

Make sure `clean_crashes.parquet` is located in the
same working directory as the notebook.

### AWS Access Denied

Check that your AWS credentials are configured and
that your account has permission to read the S3 bucket.

Contact a project contributor if dataset access
is unavailable.

### Slow Model Training

Reduce `TUNE_FRACTION` and `PERM_MAX_ROWS` in the
notebook's first code cell.

### Function or Variable Not Defined

Restart the Jupyter kernel and run all notebook
cells in order.

## Conclusion

These examples demonstrate how users can reproduce
the analysis, train the models, compare hypothetical
crash scenarios, and evaluate the results.

The project is intended for research and educational
purposes rather than individual safety predictions.
