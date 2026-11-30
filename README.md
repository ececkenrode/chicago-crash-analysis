
# Chicago Fatal Crash Analysis

## Project Overview

This project analyzes Chicago traffic crashes from 2018
through 2024 to determine which factors are most associated
with fatal crashes. We use exploratory data analysis and
machine learning to understand how environmental conditions,
road conditions, crash characteristics, and human factors
contribute to crash severity.

Our main research question is:

**Which crash, environment, road, and human factors are
most associated with a Chicago traffic crash being fatal?**

## Dataset

The data comes from two publicly available datasets
provided by the City of Chicago Open Data Portal:

- [Traffic Crashes - Crashes](https://data.cityofchicago.org/d/85ca-t3if)
- [Traffic Crashes - People](https://data.cityofchicago.org/d/u6pd-qa9d)

The datasets are collected through the Socrata REST API,
cleaned, combined, and stored in AWS S3. The cleaned
dataset contains approximately 770,000 crash records.

The target variable, `is_fatal`, identifies whether a
crash resulted in at least one fatality.

## Machine Learning Models

This project compares five classification models:

- Dummy Classifier (baseline)
- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- Histogram Gradient Boosting Classifier

Since fatal crashes make up a very small percentage of
the dataset, class weighting is used in the predictive
models to address class imbalance.

The models are tuned using randomized hyperparameter
search and stratified three-fold cross-validation.
An 80/20 training and testing split is used.

## Installation

Clone the repository:

```bash
git clone https://github.com/ececkenrode/chicago-crash-analysis.git
cd chicago-crash-analysis
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Python with scikit-learn 1.4 or newer is recommended.

## Data Access

The cleaned dataset is stored in AWS S3:

```
s3://chitown-crashes-api/clean/crashes.parquet
```

Users can place a copy of `clean_crashes.parquet` in the
same directory as the notebook.

If the local file is missing, the notebook automatically
attempts to download the dataset from AWS S3.

AWS credentials with permission to access the bucket
are required for this method.

```bash
aws configure
```

## Running the Project

1. Install the required dependencies.
2. Download the cleaned dataset or configure AWS access.
3. Open `chicago_fatal_crash_final.ipynb` in Jupyter
   Notebook or VS Code.
4. Select your Python kernel.
5. Run all cells in order.

The notebook estimates a runtime of approximately
15–30 minutes, depending on the computer.

## Model Evaluation

The models are evaluated using:

- Precision-Recall AUC (PR-AUC)
- Receiver Operating Characteristic AUC (ROC-AUC)
- Precision
- Recall
- F1 Score
- F2 Score
- Confusion matrices

PR-AUC is the primary evaluation metric because fatal
crashes are extremely rare. Accuracy alone would not
provide a meaningful measurement of model performance.

The project also uses feature importance, partial
dependence plots, and subgroup analysis to better
understand model predictions.

## Example Prediction

The `predict_risk()` function allows users to create
hypothetical crash scenarios.

```python
predict_risk(
    lighting_condition="DARKNESS",
    posted_speed_limit=40,
    crash_hour=23,
    any_pedestrian=1
)
```

The function returns a model risk score, risk percentile,
relative score compared with an average crash, and whether
the crash exceeds the selected decision threshold.

These scores are not calibrated real-world probabilities.

## Code Documentation

For detailed explanations of the classes, functions,
and model implementation, see the
[Code Documentation](CODE_DOCUMENTATION.md).

## Model Export

The final trained model is saved locally as:

```
final_model.joblib
```

This allows the trained model and its preprocessing
pipeline to be reused without retraining.

## Limitations

The models rely on historical police-reported crash
data, which may contain missing information and reporting
bias. Some important factors, such as actual impact speed,
vehicle characteristics, and emergency response times,
are not included.

This project is intended for research and educational
purposes, not individual safety predictions, insurance
decisions, or law enforcement decisions.

## Contributors

- Ethan Eckenrode
- Gerard Trinh
- Dylan Chun

All contributors assisted with the development, analysis,
and documentation of the Chicago Fatal Crash Analysis project.


## License

This project is licensed under the MIT License.
See the LICENSE file for more information.
