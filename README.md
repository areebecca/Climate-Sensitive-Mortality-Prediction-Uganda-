# Climate-Sensitive Mortality Prediction (Uganda)

## Overview
This project builds a machine learning workflow to predict whether a mortality record is climate-sensitive (`is_climate_sensitive`) using demographic, spatial, temporal, and weather features across locations in Uganda.
## Problem Statement
Vulnerable rural and peri-urban populations in Uganda face heightened health risks from local temperature and rainfall fluctuations. This project develops a modular, object-oriented machine learning pipeline to predict whether mortality records are climate-sensitive (is_climate_sensitive) from demographic, spatial, temporal, and weather data (age, gender, zone, deathdate, location, coordinates, temperature, and precipitation), benchmarked using Accuracy, F1 Score, and ROC-AUC.
## Dataset & Files
- `Train (1) (1).csv`: Training dataset (3,146 rows, 13 columns) including the target variable `is_climate_sensitive`.
- `Test (3).csv`: Test dataset (1,030 rows, 12 columns) for generating final predictions.
- `data_dictionary (1).csv`: Field definitions and metadata (13 entries).

## Methodology & Workflow
1. **Exploratory Data Analysis (EDA):**
   - Inspected shapes, data types, missing values, and summary statistics across train and test sets.
   - Analyzed target class balance (`is_climate_sensitive` ~65.1% positive vs. ~34.9% negative in training data), age distributions, precipitation patterns, and climate-sensitivity rates by gender, zone, and location.
   - Reviewed spatial distributions (`latitude` and `longitude`) and regional shifts between training and test records.
2. **Feature Engineering & Preprocessing (`ClimatePrediction` class):**
   - Extracted temporal features (`year`, `month`, `dayofyear`) from `deathdate`.
   - Imputed missing numeric values with training set medians.
   - Encoded categorical features (`zone`, `gender`, `location`) with safe handling for unseen test categories.
   - Scaled numeric features using `MinMaxScaler` and created a stratified train/validation split (`test_size=0.2`).
3. **Modeling, Evaluation & Artifact Persistence:**
   - Trained a baseline `KNeighborsClassifier` and evaluated performance using Accuracy, F1-score, and ROC-AUC.
   - Generated test set predictions and saved fitted model/preprocessing artifacts via `joblib`.

## Tech Stack & Tools
- **Language & Environment:** Python, Jupyter Notebook / Google Colab / VS Code
- **Data & ML Libraries:** `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `joblib`

## Key Observations & Next Steps
- **Age & Weather Skew:** Age is heavily right-skewed toward young children (median age `3.0`, extending above `100`), alongside skewed daily precipitation and varying regional coordinates between train and test splits.
- **Planned Improvements:**
  - Fix the coordinate string concatenation so it pairs `latitude` with `longitude`.
  - Compare one-hot / target / frequency encoding and tree/gradient-boosting models (such as `HistGradientBoostingClassifier` and `RandomForestClassifier`) against KNN.
  - Validate with spatial/group or time-aware splits alongside stratified cross-validation to test generalization across unseen locations and periods.
  - Complete the `load_model` method in `ClimatePrediction` for clean inference on new batches.
## Summary of the model
1. K-Nearest Neighbors (KNN): The KNN model recorded an accuracy of 68.73%, an F1 score of 79.50% and an AUC score of 69.26%. It demonstrated the lowest overall predictive performance among the three algorithms.

2. Random Forest Classifier: Random Forest achieved an accuracy of 73.49%, an F1 score of 80.65% and an AUC score of 80.80%. It outperformed KNN, demonstrating improved predictive accuracy and a stronger ability to distinguish between the two climate sensitivity classes.

3. Optimized XGBoost Classifier: XGBoost achieved the highest performance, recording an accuracy of 76.19%, an F1 score of 82.56% and an AUC score of 83.03%. It outperformed both KNN and Random Forest across all three evaluation metrics, making it the strongest-performing model in this comparison.

## Overall conclusion:

The comparison identifies Optimized XGBoost as the best-performing model based on accuracy, F1 score and AUC. It is therefore the leading candidate for the final Climate Sensitivity Prediction model.
## Link to Google Colab Notebook
https://colab.research.google.com/drive/1mQudEaMpwI94OgM4ecpkG0ZkLF1FToGF?usp=sharing
