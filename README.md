# Toxic Gas Detection and Identification Project

[![Challenge Data ENS](https://img.shields.io/badge/Challenge-Data%20ENS%202025-blue)](https://challengedata.ens.fr/participants/challenges/year/2025)
[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

## Challenge

This project is part of the **Challenge Data ENS 2025** competition. The challenge focuses on developing machine learning models to predict alarm levels for toxic gas detection systems based on sensor measurements from portable gas detection devices.

**Challenge Website**: [Challenge Data ENS 2025](https://challengedata.ens.fr/participants/challenges/year/2025)

The objective is to predict alarm levels (0-1) for 23 different toxic gas categories, with a critical emphasis on safety by minimizing false negatives (missed alarms) that could have serious safety consequences.

---

## Project Overview

This project implements a comprehensive machine learning pipeline to predict alarm levels (0-1) for 23 toxic gas categories based on sensor measurements from portable gas detection devices. The model prioritizes safety by minimizing false negatives (missed alarms) through a custom weighted MSE metric that penalizes missed alarms more heavily than false alarms.

### Key Highlights

- **Safety-First Approach**: Custom metric designed to minimize false negatives
- **Multiple Model Comparison**: Tests baseline and improved versions of RandomForest, XGBoost, and LightGBM
- **Comprehensive Analysis**: Includes data exploration, feature engineering, and detailed performance metrics
- **Production-Ready**: Automated pipeline from data loading to submission generation

---

## Features

- **Custom Weighted MSE Metric**: Penalizes false negatives more heavily (weight 1.2 for predictions ≥ 0.5 vs 1.0 for predictions < 0.5)
- **Comprehensive Data Exploration**: Statistical analysis, correlation studies, and visualizations
- **Feature Engineering**: Automatic creation of sensor group statistics and interaction features
- **Multiple Model Support**: 
  - Baseline RandomForest
  - Improved RandomForest (tuned hyperparameters)
  - XGBoost (optional)
  - LightGBM (optional)
- **Automatic Model Selection**: Selects best model based on custom metric
- **Submission Generation**: Automatically formats predictions for submission

---

## Data Analysis

The project includes comprehensive exploratory data analysis with visualizations to understand the dataset structure and relationships.

### Feature Correlations

The correlation heatmap reveals strong relationships between sensor groups:

![Feature Correlations](feature_correlations.png)

**Key Insights:**
- **M12-M15 group**: Very high positive correlations (0.90-0.99) indicating these sensors measure similar phenomena
- **M4-M7 group**: Strong positive correlations (0.89-0.98) suggesting related measurements
- **Negative correlations**: M12-M15 group shows negative correlations with M4-M7 group, indicating an inverse relationship
- **Humidity**: Shows weak correlations with other features, suggesting it's largely independent

### Feature Distributions

Analysis of input feature distributions:

![Feature Distributions](feature_distributions.png)

**Observations:**
- Most sensor readings (M4-M7, M12-M15, R, S2) are highly skewed with dominant peaks near zero
- **Humidity** exhibits a bimodal distribution with peaks at 0.0 and around 0.1
- **S1** and **S3** show different patterns: S1 peaks around 1.0, S3 is left-skewed with peak at 1.0
- These distributions inform feature engineering and model selection decisions

### Target Variable Distributions

Distribution of alarm levels for all 23 toxic gas categories:

![Target Distributions](target_distributions.png)

**Key Findings:**
- Most categories (c01, c02, c05-c14, c16-c21, c23) show dominant peaks at 0.0, indicating rare alarm events
- **c03, c04, c22**: Show more spread-out distributions with significant frequencies across the 0.0-1.0 range
- **c15**: Unique distribution with range from -0.4 to 0.4
- Alarm threshold (0.5) is clearly marked in all plots for reference

---

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Required Packages

| Package | Version | Purpose |
|---------|---------|---------|
| numpy | >= 1.21.0 | Numerical computations |
| pandas | >= 1.3.0 | Data manipulation |
| matplotlib | >= 3.4.0 | Visualization |
| seaborn | >= 0.11.0 | Statistical visualization |
| scikit-learn | >= 1.0.0 | Machine learning algorithms |
| xgboost | >= 1.5.0 | Gradient boosting (optional) |
| lightgbm | >= 3.3.0 | Gradient boosting (optional) |

---

## Usage

### Data Setup

Place your data files in the `Data Base/` directory with the following structure:

```
Data Base/
├── x_train_T9QMMVq.csv    # Training features
├── y_train_R0MqWmu.csv    # Training labels
└── x_test_9F13O5s.csv     # Test features
```

**Data Format:**
- **x_train.csv**: Columns - ID, Humidity, M4, M5, M6, M7, M12, M13, M14, M15, R, S1, S2, S3
- **y_train.csv**: Columns - ID, c01, c02, c03, ..., c23 (values between 0 and 1)
- **x_test.csv**: Same structure as x_train.csv

### Run Complete Pipeline

```bash
python toxic_gaz.py
```

This will execute the complete pipeline:

1. **Load and explore the data** - Statistical analysis and visualizations
2. **Test the custom metric** - Verify metric implementation
3. **Preprocess and engineer features** - Create additional features from sensor groups
4. **Train multiple models** - Baseline + improved versions
5. **Select the best model** - Based on validation performance
6. **Generate predictions** - Save to `submission.csv`

### Output Files

After running the pipeline, you'll find:

- **submission.csv**: Final predictions in submission format
- **feature_correlations.png**: Heatmap of feature correlations
- **target_distributions.png**: Distribution plots for all 23 target variables
- **feature_distributions.png**: Distribution plots for all input features

---

## Project Structure

```
.
├── toxic_gaz.py              # Main pipeline script
├── requirements.txt          # Python dependencies
├── README.md                 # Project documentation
├── fix_unicode.py            # Utility script for Unicode handling
├── .vscode/                  # VS Code settings
│   └── settings.json
├── Data Base/                # Data directory
│   ├── x_train_T9QMMVq.csv  # Training features
│   ├── y_train_R0MqWmu.csv  # Training labels
│   └── x_test_9F13O5s.csv   # Test features
├── submission.csv            # Generated predictions (created after run)
├── feature_correlations.png  # Feature correlation visualization
├── target_distributions.png  # Target variable distributions
└── feature_distributions.png # Feature distributions
```

---

## Implementation Details

### Custom Metric

The custom weighted MSE metric is designed to prioritize safety by penalizing false negatives more heavily:

```
For each prediction ŷᵢ:
  fᵢ = 1.2 if ŷᵢ >= 0.5 (alarm zone)
  fᵢ = 1.0 if ŷᵢ < 0.5 (safe zone)

Weighted MSE = mean(fᵢ × (yᵢ - ŷᵢ)²)
Final Score = sqrt(Weighted MSE)
```

This penalizes false negatives (missed alarms) more heavily than false positives, aligning with the safety-first objective.

### Feature Engineering

The pipeline automatically creates additional features:

- **M4-M7 group statistics**: mean, std, max, min
- **M12-M15 group statistics**: mean, std, max, min
- **S1-S3 + R statistics**: mean, std
- **Humidity interactions**: cross-products with sensor readings

This increases the feature count from 13 to 31 features, providing more information for the models.

### Model Selection

Models are evaluated using the custom weighted MSE metric on a validation set (20% of training data). The model with the lowest validation score is selected for final predictions.

### Hyperparameters

#### Baseline RandomForest
| Parameter | Value |
|-----------|-------|
| n_estimators | 5 |
| max_depth | 7 |
| min_samples_split | 0.01 |
| min_samples_leaf | 30 |

#### Improved RandomForest
| Parameter | Value |
|-----------|-------|
| n_estimators | 100 |
| max_depth | 15 |
| min_samples_split | 10 |
| min_samples_leaf | 5 |
| max_features | 'sqrt' |

#### XGBoost
| Parameter | Value |
|-----------|-------|
| n_estimators | 100 |
| max_depth | 7 |
| learning_rate | 0.1 |
| subsample | 0.8 |
| colsample_bytree | 0.8 |

#### LightGBM
| Parameter | Value |
|-----------|-------|
| n_estimators | 100 |
| max_depth | 7 |
| learning_rate | 0.1 |
| num_leaves | 31 |

---

## Results

### Model Comparison

The following table compares all models tested on the validation set:

| Model | Validation Score (Custom RMSE) | Recall | Precision | False Negatives Rate |
|-------|-------------------------------|--------|-----------|---------------------|
| **XGBoost** ⭐ | **0.024461** | **96.70%** | **97.32%** | **0.36%** |
| Improved RandomForest | 0.024748 | 95.69% | 98.38% | 0.48% |
| LightGBM | 0.036213 | 93.98% | 96.22% | 0.66% |
| Baseline RandomForest | 0.123943 | 63.97% | 86.54% | 3.98% |

⭐ **Best Model Selected**

### Performance Metrics

The selected model (XGBoost) achieved excellent performance:

- **Custom Weighted RMSE**: 0.024461 (primary metric)
- **Recall (Sensitivity)**: 96.70% - Excellent detection of actual alarms
- **Precision**: 97.32% - High accuracy of predicted alarms
- **False Negatives Rate**: 0.36% - Very low missed alarm rate (critical for safety)
- **False Positives Rate**: 0.29% - Acceptable false alarm rate

### Confusion Matrix Analysis (Validation Set)

For the best model (XGBoost) on validation set:

- **True Positives**: 99,628 (10.67%) - Correct alarms detected
- **False Positives**: 2,742 (0.29%) - False alarms
- **False Negatives**: 3,402 (0.36%) - Missed alarms ⚠️
- **True Negatives**: 827,729 (88.67%) - Correct safe predictions

The model successfully minimizes false negatives while maintaining high precision, which is crucial for safety-critical applications.

---

## Performance Metrics

The script reports comprehensive metrics:

- **Custom Weighted RMSE**: Primary metric (lower is better)
- **Standard MSE/RMSE**: For comparison with traditional metrics
- **Confusion Analysis**: True positives, false positives, false negatives, true negatives
- **Recall**: Proportion of actual alarms correctly detected (critical for safety)
- **Precision**: Proportion of predicted alarms that were correct

---

## Safety Focus

This project prioritizes **minimizing false negatives** (missed alarms) over false positives. A missed alarm in a toxic gas detection system could have serious safety consequences, so the custom metric and model selection process are designed to favor models that detect alarms reliably, even if this means more false alarms.

The selected model achieves a false negative rate of only **0.36%**, meaning that out of 1000 actual alarm situations, the model will miss only 3-4 alarms, which is acceptable for safety-critical applications.

---

## Customization

You can modify the pipeline by editing `toxic_gaz.py`:

- **Adjust validation split**: Change `validation_split` parameter in `preprocess_data()` (default: 0.2)
- **Enable feature scaling**: Set `scale_features=True` in `preprocess_data()` (default: False)
- **Modify hyperparameters**: Edit parameters in model training functions
- **Add custom models**: Create new training functions following the existing pattern
- **Change data paths**: Update file paths in the `load_data()` call in `main()`

---

## Troubleshooting

### Data Files Not Found

Ensure the data files are in the `Data Base/` directory with the correct names:
- `x_train_T9QMMVq.csv`
- `y_train_R0MqWmu.csv`
- `x_test_9F13O5s.csv`

Or update the paths in `toxic_gaz.py` line 875-879.

### XGBoost/LightGBM Not Available

The script will work without these packages but will skip those models. Install them for potentially better performance:

```bash
pip install xgboost lightgbm
```

### Memory Issues

If you encounter memory errors:

- Reduce `n_estimators` in model configurations
- Disable feature engineering by setting `feature_engineering=False` in `preprocess_data()`
- Use a smaller validation split (e.g., 0.1 instead of 0.2)

### PowerShell Execution Policy Error

If you encounter PowerShell script execution errors when activating the virtual environment:

- Use the Python interpreter directly: `.venv\Scripts\python.exe toxic_gaz.py`
- Or configure VS Code settings (see `.vscode/settings.json`)

---

## License

This project is provided as-is for educational and competition purposes.

---

## Author

Toxic Gas Detection ML Pipeline

**Challenge**: [Challenge Data ENS 2025](https://challengedata.ens.fr/participants/challenges/year/2025)

---

## Acknowledgments

- Challenge Data ENS for organizing the competition
- The open-source machine learning community for excellent tools and libraries
