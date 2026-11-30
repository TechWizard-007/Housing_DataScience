# California Housing Price Prediction

An end-to-end machine learning project that predicts median housing
values in California using demographic, geographical, and socioeconomic
attributes.

Built with Python and Scikit-learn, this project explores the
fundamental workflow of supervised machine learning: dataset
exploration, preprocessing, model training, evaluation, serialization,
and inference.

------------------------------------------------------------------------

## Overview

The objective of this project is to predict the median house value of a
California residential area based on characteristics such as:

-   Geographical location (latitude and longitude)
-   Housing median age
-   Total rooms and bedrooms
-   Population and households
-   Median income
-   Ocean proximity

The project uses a **Random Forest Regressor** to learn relationships
between these features and median housing values.

It also implements reusable preprocessing pipelines and model
persistence, allowing predictions to be generated without retraining the
model every time.

## Machine Learning Workflow

The project follows two primary workflows:

1.  Model training
2.  Model inference

### 1. Model Training

The original dataset is divided into training and testing subsets using
stratified sampling based on median income categories.

The training data is then passed through a preprocessing pipeline before
being used to train a Random Forest Regressor.

The trained model and fitted preprocessing pipeline are serialized using
Joblib.

### 2. Model Inference

Once the model has been trained, new housing records can be supplied
through an input CSV file.

The saved preprocessing pipeline transforms the incoming data, and the
trained model generates predictions.

The predictions are then exported into an output CSV file.

------------------------------------------------------------------------

## Architecture

### High-Level Architecture

``` mermaid
flowchart TD
    A["California Housing Dataset"] --> B["Data Preparation"]
    B --> C["Stratified Train-Test Split"]
    C --> D["Training Dataset"]
    C --> E["Held-out Test Dataset"]
    D --> F["Feature Preprocessing"]
    F --> G["Random Forest Regressor"]
    G --> H["Trained Model"]
    F --> I["Fitted Preprocessing Pipeline"]
    H --> J["Joblib Serialization"]
    I --> J
    J --> K["model.pkl + pipeline.pkl"]
    E --> L["Inference Input"]
    K --> M["Model Loading"]
    L --> M
    M --> N["Preprocessing + Prediction"]
    N --> O["Predicted Housing Values"]
    O --> P["output.csv"]
```

### Data Preprocessing Architecture

The preprocessing stage uses Scikit-learn's `ColumnTransformer` to apply
different transformations to numerical and categorical features.

``` mermaid
flowchart TD
    A["Housing Features"] --> B["ColumnTransformer"]
    B --> C["Numerical Features"]
    B --> D["Categorical Features"]

    C --> E["SimpleImputer"]
    E --> F["Median Imputation"]
    F --> G["StandardScaler"]

    D --> H["OneHotEncoder"]
    H --> I["Categorical Encoding"]

    G --> J["Combined Feature Matrix"]
    I --> J
    J --> K["Random Forest Regressor"]
```

### Training and Inference Lifecycle

``` mermaid
flowchart TD
    A["main.py"] --> B{"Model Exists?"}

    B -->|No| C["Load housing.csv"]
    C --> D["Stratified Split"]
    D --> E["Fit Preprocessing Pipeline"]
    E --> F["Train Random Forest"]
    F --> G["Save Model and Pipeline"]

    B -->|Yes| H["Load Saved Model"]
    H --> I["Load Saved Pipeline"]
    I --> J["Read input.csv"]
    J --> K["Transform Input"]
    K --> L["Generate Predictions"]
    L --> M["Export output.csv"]
```

------------------------------------------------------------------------

## Machine Learning Implementation

### Dataset

The project uses the California Housing dataset.

  Property                             Value
  ------------------- ----------------------
  Total records                       20,640
  Total columns                           10
  Input features                           9
  Prediction target                        1
  Target variable       `median_house_value`

### Features

  Feature                Description
  ---------------------- ----------------------------
  `longitude`            Geographic longitude
  `latitude`             Geographic latitude
  `housing_median_age`   Median age of houses
  `total_rooms`          Total rooms in the area
  `total_bedrooms`       Total bedrooms in the area
  `population`           Population of the area
  `households`           Number of households
  `median_income`        Median income
  `ocean_proximity`      Proximity to the ocean

**Target:** `median_house_value`

### Train-Test Splitting

The project uses `StratifiedShuffleSplit` to preserve the distribution
of median income categories across training and testing datasets.

Income categories are created using:

``` python
pd.cut(
    housing["median_income"],
    bins=[0, 1.5, 3.0, 4.5, 6.0, np.inf],
    labels=[1, 2, 3, 4, 5]
)
```

The dataset is divided into:

  Split        Records   Percentage
  ---------- --------- ------------
  Training      16,512          80%
  Testing        4,128          20%

The random state is set to `42` for reproducibility.

### Preprocessing

Two separate preprocessing pipelines are implemented.

**Numerical Pipeline**

1.  `SimpleImputer(strategy="median")` handles missing numerical values.
2.  `StandardScaler()` standardizes numerical features.

**Categorical Pipeline**

1.  `OneHotEncoder(handle_unknown="ignore")` converts categorical values
    into numerical representations.

Both pipelines are combined through Scikit-learn's `ColumnTransformer`.

### Model Selection

The earlier experimental implementation (`main_old.py`) explores three
regression algorithms:

-   Linear Regression
-   Decision Tree Regression
-   Random Forest Regression

It also uses 10-fold cross-validation with Root Mean Squared Error as
the scoring metric.

The final implementation uses:

``` python
RandomForestRegressor(random_state=42)
```

The model is trained using the preprocessed training dataset.

------------------------------------------------------------------------

## Model Evaluation

Model performance is evaluated using four regression metrics:

  Metric   Description
  -------- ------------------------------
  MAE      Mean Absolute Error
  MSE      Mean Squared Error
  RMSE     Root Mean Squared Error
  R²       Coefficient of Determination

### Evaluation Results

The following results were obtained from the 4,128 records in the
evaluation dataset.

  Metric                 Result
  ---------- ------------------
  MAE                 30,929.48
  MSE          2,227,619,887.47
  RMSE                47,197.67
  R² Score               0.8291

The R² score indicates that the model explains approximately 82.91% of
the variance in the evaluated housing values.

*Note: These metrics describe the predictions recorded in the supplied
evaluation CSV. They are not a guarantee of performance on arbitrary
future housing data.*

------------------------------------------------------------------------

## Model Persistence

The project uses Joblib to serialize the trained model and preprocessing
pipeline.

  Artifact         Purpose
  ---------------- ------------------------------------------
  `model.pkl`      Stores the trained Random Forest model
  `pipeline.pkl`   Stores the fitted preprocessing pipeline

Separating the model and preprocessing pipeline ensures that incoming
data receives the same transformations used during training.

This avoids fitting a new scaler or encoder during inference.

------------------------------------------------------------------------

## Getting Started

### Prerequisites

-   Python 3.12
-   [uv](https://docs.astral.sh/uv/)
-   Git

### Installation

Clone the repository:

``` bash
git clone https://github.com/YOUR_USERNAME/Housing-DataScience.git
cd Housing-DataScience
```

Install the project dependencies:

``` bash
uv sync
```

### Training

Ensure the original dataset is available at:

``` text
data/raw/housing.csv
```

Run:

``` bash
uv run python src/main.py
```

When the model artifacts do not exist, the program trains the model and
saves the serialized artifacts.

### Inference

Once the model and preprocessing artifacts exist, provide the input
dataset at the configured inference input path.

Run the program again:

``` bash
uv run python src/main.py
```

The program loads the saved artifacts, generates predictions, and
exports them to `output.csv`.

### Evaluation

Run the evaluation script:

``` bash
uv run python src/scoreTest.py
```

The evaluation CSV must contain the actual target column
`median_house_value` and the predicted target column
`median_house_value_ML_Model`.

------------------------------------------------------------------------

## Project Structure

``` text
Housing-DataScience/
│
├── data/
│   ├── raw/
│   │   └── housing.csv
│   │
│   ├── evaluation/
│   │   └── input - Copy.csv
│   │
│   └── predictions/
│       ├── input.csv
│       └── output.csv
│
├── artifacts/
│   ├── model.pkl
│   └── pipeline.pkl
│
├── src/
│   ├── main.py
│   ├── main_old.py
│   └── scoreTest.py
│
├── README.md
├── pyproject.toml
├── uv.lock
├── .python-version
├── .gitignore
└── LICENSE
```

------------------------------------------------------------------------

## Technology Stack

-   **Language:** Python
-   **Data Processing:** Pandas, NumPy
-   **Machine Learning:** Scikit-learn
-   **Model Persistence:** Joblib
-   **Environment and Dependency Management:** uv
-   **Version Control:** Git

------------------------------------------------------------------------

## Current Scope and Limitations

This project focuses on classical supervised machine learning and
batch-based inference.

Some limitations and possible future improvements include:

-   Hyperparameter optimization for Random Forest.
-   More comprehensive model comparison.
-   Improved cross-validation using the complete preprocessing pipeline.
-   Residual analysis and error visualization.
-   A dedicated inference interface or REST API.
-   Experiment tracking and model versioning.
-   Automated tests for data preprocessing and prediction.

The current implementation is a learning-oriented ML pipeline rather
than a deployed production prediction service.

------------------------------------------------------------------------

## Learning Outcomes

Through this project, I explored:

-   Supervised machine learning and regression.
-   Stratified sampling and dataset splitting.
-   Numerical and categorical feature preprocessing.
-   Scikit-learn pipelines and `ColumnTransformer`.
-   Ensemble learning with Random Forest.
-   Cross-validation and regression evaluation.
-   Model serialization and inference.
-   Reproducible Python environments.

------------------------------------------------------------------------

**Project:** California Housing Price Prediction\
**Domain:** Machine Learning / Regression\
**Status:** Completed learning project
