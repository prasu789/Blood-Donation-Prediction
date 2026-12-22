# Blood Donation Prediction Using Machine Learning

## Project Overview

This project applies supervised machine learning to predict whether a
person will donate blood in March 2007, using historical blood-donation
information. It is a binary classification task.

The project is implemented in a Jupyter Notebook and covers data
loading, data understanding, data cleaning, exploratory data analysis
(EDA), feature engineering, model training, model comparison,
evaluation, cross-validation, feature interpretation, and an example
prediction.

## Project Objectives

-   Understand the donor-history dataset and its features.
-   Explore the distribution of donation and non-donation outcomes.
-   Prepare the data for machine learning.
-   Create an additional feature representing historical donation
    frequency.
-   Train and compare multiple classification algorithms.
-   Evaluate model performance using several classification metrics.
-   Use cross-validation to check the stability of model performance.
-   Examine which input features contribute to predictions.
-   Demonstrate how the trained model can score an example donor record.

## Dataset Description

The notebook uses the **Warm Up: Predict Blood Donations** training
dataset.

The target column is:

-   `Made Donation in March 2007` -- the outcome to predict. `1`
    represents a donation and `0` represents no donation.

The donor-history predictor columns used by the notebook include:

-   `Months since Last Donation`
-   `Number of Donations`
-   `Total Volume Donated (c.c.)`
-   `Months since First Donation`

The notebook also removes the `Unnamed: 0` column when it is present
because it is an index-like column rather than a donor-history
predictor.

The notebook expects the CSV file to be named:

`Warm_Up_Predict_Blood_Donations_-_Traning_Data(3).csv`

If your file has a different name or is stored in another folder, update
`DATA_PATH` in the dataset-loading section of the notebook.

## Project Workflow

### 1. Import Libraries and Configure the Project

The notebook uses Python libraries for data processing, visualisation,
and machine learning. A fixed random state of `42` is used for
reproducibility.

### 2. Load the Dataset

The CSV dataset is loaded into a Pandas DataFrame. The notebook displays
the dataset shape and a preview of the records.

### 3. Understand the Data

Initial analysis includes: - Column names and data types. - Dataset
dimensions. - Descriptive statistics. - Missing-value counts. -
Duplicate-row count.

### 4. Data Quality Checks and Preprocessing

The notebook: - Creates a working copy of the original dataset. -
Removes `Unnamed: 0` if present. - Checks that the target column
exists. - Reviews target values and missing values. - Removes exact
duplicate records. - Removes records with a missing target. - Converts
the target to integer format. - Separates predictor variables (`X`) from
the target (`y`).

Missing numerical predictor values are handled inside the machine
learning pipelines using median imputation.

### 5. Exploratory Data Analysis (EDA)

The notebook explores the dataset through visualisations and descriptive
analysis, including: - Target class counts and percentages. - Histograms
of predictor variables. - Boxplots to inspect the spread and unusual
values in the predictors. - A correlation heatmap for numerical
variables. - Boxplots comparing predictor distributions across donation
outcomes. - Printed observations about the dataset and target
distribution.

### 6. Feature Engineering

A new feature is created:

`Donations per Month Since First`

It is calculated as:

``` python
Number of Donations / (Months since First Donation + 1)
```

Adding `1` to the denominator avoids division by zero. The original
donor-history features are retained.

### 7. Train-Test Split

The data is split into: - 80% training data. - 20% testing data.

The split uses `random_state=42` and stratification on the target
variable to preserve the class proportions in both sets.

### 8. Build Classification Models

The notebook defines nine machine learning pipelines:

1.  **Dummy Baseline** -- a simple baseline that predicts the most
    frequent class.
2.  **Logistic Regression** -- a linear classification algorithm with
    standard scaling and class weighting.
3.  **K-Nearest Neighbors (KNN)** -- predicts based on the labels of
    nearby training observations, with standard scaling.
4.  **Support Vector Machine (SVM)** -- uses an SVC classifier with
    probability estimates and class weighting.
5.  **Decision Tree** -- a tree-based classifier with a maximum depth of
    4 and class weighting.
6.  **Random Forest** -- an ensemble of 300 decision trees with class
    weighting.
7.  **Extra Trees** -- an ensemble of 300 randomized trees with class
    weighting.
8.  **Gradient Boosting** -- a boosting classifier that builds an
    ensemble sequentially.
9.  **Histogram Gradient Boosting** -- a histogram-based gradient
    boosting classifier.

Median imputation is included in the pipelines. Standard scaling is
applied to Logistic Regression, KNN, and SVM.

### 9. Train Models and Compare Performance

Each model is fitted on the training data and evaluated on the held-out
test data. The notebook records training time and calculates:

  -----------------------------------------------------------------------
  Metric                              Description
  ----------------------------------- -----------------------------------
  Accuracy                            Overall proportion of correct
                                      predictions.

  Precision                           Proportion of predicted donations
                                      that are actual donations.

  Recall                              Proportion of actual donations
                                      correctly identified.

  F1-score                            Harmonic mean of precision and
                                      recall.

  ROC-AUC                             Measures how well the model ranks
                                      positive cases above negative
                                      cases.

  PR-AUC                              Summarises precision-recall
                                      performance and is useful when the
                                      positive class is less common.
  -----------------------------------------------------------------------

The results are collected in a model-comparison table and visualised
using a bar chart.

### 10. Detailed Evaluation of the Leading Model

The notebook identifies the leading model by test PR-AUC and examines
its predictions in more detail. It generates a classification report and
confusion matrix, along with ROC and precision-recall curves where score
outputs are available.

**Evaluation note:** The notebook uses the held-out test comparison to
identify its leading model. For a stricter estimate of generalisation,
model selection should be performed using training/validation data or
cross-validation, with the test set reserved for one final evaluation.

### 11. Cross-Validation Check

The notebook uses 5-fold `StratifiedKFold` cross-validation with
shuffling and random state `42`.

Cross-validation evaluates the model pipelines across multiple
stratified folds and reports metrics including accuracy, precision,
recall, F1-score, ROC-AUC, and average precision/PR-AUC. This provides
an additional view of performance beyond a single train-test split.

### 12. Final Model Recommendation

The notebook displays the leading model from the held-out test
comparison and the leading model from the cross-validation comparison.
These results can be reviewed together when choosing a candidate model.

The actual model names and metric values should be taken from the
notebook outputs after execution; they are not hard-coded in this
README.

### 13. Feature Importance and Model Interpretation

Permutation importance is calculated using the test data and average
precision as the scoring metric. The notebook presents
feature-importance results to help identify which donor-history
variables have the greatest effect on model performance.

Permutation importance indicates how much model performance changes when
a feature's values are shuffled. It describes the fitted model's
predictive behaviour and does not establish a causal relationship.

### 14. Example Prediction for a New Donor

The notebook creates an illustrative donor record using the same feature
names and units as the training data. If the engineered
donation-frequency feature is used, it is calculated for the example as
well.

The example demonstrates how a trained pipeline can produce a prediction
for a new record. The example values are illustrative and should be
replaced with valid donor-history data for any real evaluation.

### 15. Challenges Faced and Techniques Used

The project addresses practical machine learning considerations such
as: - Checking missing values and duplicate records. - Understanding the
target-class distribution. - Avoiding the use of an index-like column as
a predictor. - Handling missing numerical values through pipeline-based
imputation. - Comparing different model families. - Evaluating
performance with more than accuracy alone. - Using stratified splitting
and cross-validation to assess model performance.

### 16--17. Project Conclusion

The notebook concludes by summarising the dataset, target distribution,
model comparison, and leading model results. It demonstrates an
end-to-end supervised learning workflow for predicting blood donation
outcomes from donor-history information.

The predictions should be used only to support planning and outreach.
They must not replace donor consent, medical screening, or formal
donor-eligibility decisions. Further validation on recent and
representative donor data is necessary before real-world use.

## Technologies and Libraries Used

-   Python
-   Jupyter Notebook
-   NumPy
-   Pandas
-   Matplotlib
-   Seaborn
-   Scikit-learn

## Installation

Install the required packages:

``` bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

## How to Run the Project

1.  Download or clone the repository.

2.  Place the training CSV file in the project folder.

3.  Confirm that the CSV filename matches the `DATA_PATH` value in the
    notebook, or update `DATA_PATH` to the correct location.

4.  Install the required Python libraries.

5.  Open a terminal in the project folder and run:

    ``` bash
    jupyter notebook
    ```

6.  Open `Blood_Donation_Prediction_Final_project(1).ipynb`.

7.  Run the notebook cells in order, from the first section to the
    conclusion.

8.  Review the generated charts, model comparison, cross-validation
    results, and evaluation metrics.

## Suggested Repository Structure

``` text
Blood-Donation-Prediction/
│
├── Blood_Donation_Prediction_Final_project(1).ipynb
├── Warm_Up_Predict_Blood_Donations_-_Traning_Data(3).csv
└── README.md
```

The CSV filename above reflects the filename expected by the notebook.
If you use a different filename, update the notebook path. Do not upload
the dataset to a public repository unless its licence and sharing terms
permit redistribution.

## Conclusion

This project demonstrates how machine learning can be applied to
historical donor information to predict whether a person may donate
blood in March 2007. It includes data preparation, exploratory analysis,
feature engineering, nine classification pipelines, model comparison,
cross-validation, evaluation plots, and permutation-based feature
interpretation.

The results provide a starting point for understanding donor patterns
and supporting outreach planning. Any practical use requires further
validation and must preserve donor consent and medical eligibility
safeguards.
