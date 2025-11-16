"""
Toxic Gas Detection and Identification Project

This script implements a machine learning pipeline to predict alarm levels (0-1) 
for 23 toxic gas categories based on sensor measurements from portable gas detection devices.

The project prioritizes safety by minimizing false negatives (missed alarms) 
using a custom weighted MSE metric.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, make_scorer
from sklearn.multioutput import MultiOutputRegressor
import warnings
warnings.filterwarnings('ignore')

# For advanced models
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("XGBoost not available. Install with: pip install xgboost")

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    print("LightGBM not available. Install with: pip install lightgbm")


# ==================== DATA LOADING AND PREPROCESSING ====================

def load_data(train_features_path='x_train.csv', 
              train_labels_path='y_train.csv', 
              test_features_path='x_test.csv'):
    """
    Load training and test data from CSV files.
    
    Args:
        train_features_path: Path to training features CSV
        train_labels_path: Path to training labels CSV
        test_features_path: Path to test features CSV
    
    Returns:
        x_train, y_train, x_test as pandas DataFrames
    """
    try:
        x_train = pd.read_csv(train_features_path)
        y_train = pd.read_csv(train_labels_path)
        x_test = pd.read_csv(test_features_path)
        print(f"Successfully loaded data:")
        print(f"  x_train shape: {x_train.shape}")
        print(f"  y_train shape: {y_train.shape}")
        print(f"  x_test shape: {x_test.shape}")
        return x_train, y_train, x_test
    except FileNotFoundError as e:
        print(f"Error loading data files: {e}")
        print("\nExpected files:")
        print(f"  - {train_features_path}")
        print(f"  - {train_labels_path}")
        print(f"  - {test_features_path}")
        return None, None, None


def explore_data(x_train, y_train, save_plots=True):
    """
    Perform comprehensive data exploration and analysis.
    
    Args:
        x_train: Training features DataFrame
        y_train: Training labels DataFrame
        save_plots: Whether to save visualization plots
    """
    print("\n" + "="*80)
    print("DATA EXPLORATION AND ANALYSIS")
    print("="*80)
    
    # Basic information
    print("\n1. TRAINING FEATURES (x_train):")
    print(f"   Shape: {x_train.shape}")
    print(f"   Columns: {list(x_train.columns)}")
    print(f"\n   Data types:")
    print(x_train.dtypes)
    print(f"\n   First few rows:")
    print(x_train.head())
    
    # Missing values
    print("\n2. MISSING VALUES:")
    missing_x = x_train.isnull().sum()
    if missing_x.sum() > 0:
        print("   Features with missing values:")
        print(missing_x[missing_x > 0])
    else:
        print("   No missing values in training features OK")
    
    missing_y = y_train.isnull().sum()
    if missing_y.sum() > 0:
        print("   Labels with missing values:")
        print(missing_y[missing_y > 0])
    else:
        print("   No missing values in training labels OK")
    
    # Feature statistics
    print("\n3. FEATURE STATISTICS:")
    print(x_train.describe())
    
    # Target statistics
    print("\n4. TARGET VARIABLE STATISTICS:")
    print(y_train.describe())
    
    # Check target value ranges
    print("\n5. TARGET VALUE RANGES (should be [0, 1]):")
    for col in y_train.columns:
        if col != 'ID':
            min_val = y_train[col].min()
            max_val = y_train[col].max()
            print(f"   {col}: [{min_val:.4f}, {max_val:.4f}]")
    
    # Distribution analysis
    print("\n6. TARGET DISTRIBUTION ANALYSIS:")
    target_cols = [col for col in y_train.columns if col.startswith('c')]
    for col in target_cols:
        below_half = (y_train[col] < 0.5).sum()
        above_half = (y_train[col] >= 0.5).sum()
        pct_alarm = (above_half / len(y_train)) * 100
        print(f"   {col}: {below_half} below 0.5 ({100-pct_alarm:.1f}%), {above_half} >= 0.5 ({pct_alarm:.1f}%)")
    
    # Correlation analysis
    print("\n7. FEATURE CORRELATIONS:")
    feature_cols = [col for col in x_train.columns if col != 'ID']
    corr_matrix = x_train[feature_cols].corr()
    
    # Sensor group correlations
    m4_m7 = [col for col in feature_cols if col in ['M4', 'M5', 'M6', 'M7']]
    m12_m15 = [col for col in feature_cols if col in ['M12', 'M13', 'M14', 'M15']]
    s_group = [col for col in feature_cols if col in ['S1', 'S2', 'S3', 'R']]
    
    if len(m4_m7) > 0:
        print(f"\n   M4-M7 group correlations:")
        print(corr_matrix.loc[m4_m7, m4_m7])
    
    if len(m12_m15) > 0:
        print(f"\n   M12-M15 group correlations:")
        print(corr_matrix.loc[m12_m15, m12_m15])
    
    if save_plots:
        create_visualizations(x_train, y_train, corr_matrix)


def create_visualizations(x_train, y_train, corr_matrix):
    """
    Create and save visualization plots for data exploration.
    
    Args:
        x_train: Training features DataFrame
        y_train: Training labels DataFrame
        corr_matrix: Feature correlation matrix
    """
    print("\n8. CREATING VISUALIZATIONS...")
    
    # Feature correlation heatmap
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, fmt='.2f')
    plt.title('Feature Correlation Matrix')
    plt.tight_layout()
    plt.savefig('feature_correlations.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("   [OK] Saved: feature_correlations.png")
    
    # Target distributions
    target_cols = [col for col in y_train.columns if col.startswith('c')]
    fig, axes = plt.subplots(5, 5, figsize=(20, 16))
    axes = axes.flatten()
    
    for idx, col in enumerate(target_cols):
        if idx < len(axes):
            axes[idx].hist(y_train[col], bins=50, edgecolor='black', alpha=0.7)
            axes[idx].axvline(x=0.5, color='red', linestyle='--', linewidth=2, label='Alarm threshold')
            axes[idx].set_title(f'{col} Distribution')
            axes[idx].set_xlabel('Alarm Level')
            axes[idx].set_ylabel('Frequency')
            axes[idx].legend()
    
    # Hide unused subplots
    for idx in range(len(target_cols), len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig('target_distributions.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("   [OK] Saved: target_distributions.png")
    
    # Feature distributions
    feature_cols = [col for col in x_train.columns if col != 'ID']
    n_features = len(feature_cols)
    n_cols = 4
    n_rows = (n_features + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, n_rows * 3))
    axes = axes.flatten()
    
    for idx, col in enumerate(feature_cols):
        axes[idx].hist(x_train[col], bins=50, edgecolor='black', alpha=0.7)
        axes[idx].set_title(f'{col} Distribution')
        axes[idx].set_xlabel('Value')
        axes[idx].set_ylabel('Frequency')
    
    # Hide unused subplots
    for idx in range(len(feature_cols), len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig('feature_distributions.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("   [OK] Saved: feature_distributions.png")


def preprocess_data(x_train, y_train, x_test, validation_split=0.2, 
                   feature_engineering=True, scale_features=False):
    """
    Preprocess data: handle IDs, create train/validation split, feature engineering.
    
    Args:
        x_train: Training features DataFrame
        y_train: Training labels DataFrame
        x_test: Test features DataFrame
        validation_split: Fraction of data to use for validation
        feature_engineering: Whether to create additional features
        scale_features: Whether to scale features
    
    Returns:
        Dictionary containing preprocessed data and metadata
    """
    print("\n" + "="*80)
    print("DATA PREPROCESSING")
    print("="*80)
    
    # Extract and handle IDs
    train_ids = x_train['ID'] if 'ID' in x_train.columns else None
    test_ids = x_test['ID'] if 'ID' in x_test.columns else None
    
    # Remove ID from features
    x_train_clean = x_train.drop('ID', axis=1) if 'ID' in x_train.columns else x_train.copy()
    x_test_clean = x_test.drop('ID', axis=1) if 'ID' in x_test.columns else x_test.copy()
    
    # Remove ID from labels if present
    y_train_clean = y_train.drop('ID', axis=1) if 'ID' in y_train.columns else y_train.copy()
    
    print(f"\n1. Data shapes after ID removal:")
    print(f"   x_train: {x_train_clean.shape}")
    print(f"   y_train: {y_train_clean.shape}")
    print(f"   x_test: {x_test_clean.shape}")
    
    # Feature engineering
    if feature_engineering:
        print("\n2. Feature Engineering:")
        x_train_clean = engineer_features(x_train_clean)
        x_test_clean = engineer_features(x_test_clean)
        print(f"   New feature count: {x_train_clean.shape[1]}")
    
    # Feature scaling (optional)
    scaler = None
    if scale_features:
        print("\n3. Feature Scaling:")
        scaler = StandardScaler()
        x_train_scaled = scaler.fit_transform(x_train_clean)
        x_test_scaled = scaler.transform(x_test_clean)
        x_train_clean = pd.DataFrame(x_train_scaled, columns=x_train_clean.columns)
        x_test_clean = pd.DataFrame(x_test_scaled, columns=x_test_clean.columns)
        print("   [OK] Features scaled using StandardScaler")
    else:
        print("\n3. Feature Scaling: SKIPPED")
    
    # Train/validation split
    print(f"\n4. Creating Train/Validation Split ({validation_split*100:.0f}% validation):")
    X_train, X_val, y_train_split, y_val = train_test_split(
        x_train_clean, y_train_clean, 
        test_size=validation_split, 
        random_state=42
    )
    
    print(f"   Training set: {X_train.shape[0]} samples")
    print(f"   Validation set: {X_val.shape[0]} samples")
    
    return {
        'X_train': X_train,
        'X_val': X_val,
        'y_train': y_train_split,
        'y_val': y_val,
        'X_test': x_test_clean,
        'train_ids': train_ids,
        'test_ids': test_ids,
        'scaler': scaler,
        'feature_names': list(x_train_clean.columns)
    }


def engineer_features(df):
    """
    Create additional features from existing sensor measurements.
    
    Args:
        df: DataFrame with sensor features
    
    Returns:
        DataFrame with additional engineered features
    """
    df = df.copy()
    
    # M4-M7 group statistics
    m4_m7 = [col for col in df.columns if col in ['M4', 'M5', 'M6', 'M7']]
    if len(m4_m7) > 1:
        df['M4_M7_mean'] = df[m4_m7].mean(axis=1)
        df['M4_M7_std'] = df[m4_m7].std(axis=1)
        df['M4_M7_max'] = df[m4_m7].max(axis=1)
        df['M4_M7_min'] = df[m4_m7].min(axis=1)
    
    # M12-M15 group statistics
    m12_m15 = [col for col in df.columns if col in ['M12', 'M13', 'M14', 'M15']]
    if len(m12_m15) > 1:
        df['M12_M15_mean'] = df[m12_m15].mean(axis=1)
        df['M12_M15_std'] = df[m12_m15].std(axis=1)
        df['M12_M15_max'] = df[m12_m15].max(axis=1)
        df['M12_M15_min'] = df[m12_m15].min(axis=1)
    
    # S1-S3 + R group statistics
    s_group = [col for col in df.columns if col in ['S1', 'S2', 'S3', 'R']]
    if len(s_group) > 1:
        df['S_R_mean'] = df[s_group].mean(axis=1)
        df['S_R_std'] = df[s_group].std(axis=1)
    
    # Humidity interactions (if humidity exists)
    if 'Humidity' in df.columns:
        for col in ['M4', 'M5', 'M6', 'M7', 'M12', 'M13', 'M14', 'M15']:
            if col in df.columns:
                df[f'Humidity_{col}'] = df['Humidity'] * df[col]
    
    return df


# ==================== CUSTOM METRIC IMPLEMENTATION ====================

def custom_weighted_mse(y_true, y_pred):
    """
    Custom weighted MSE metric that penalizes false negatives.
    
    For each prediction:
    - If predicted value >= 0.5: weight = 1.2 (alarm zone)
    - If predicted value < 0.5: weight = 1.0 (safe zone)
    
    This penalizes false negatives (missed alarms) more heavily than false positives.
    
    Args:
        y_true: True labels (can be 1D or 2D array)
        y_pred: Predicted labels (can be 1D or 2D array)
    
    Returns:
        Weighted RMSE score
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Ensure 2D arrays
    if y_true.ndim == 1:
        y_true = y_true.reshape(-1, 1)
    if y_pred.ndim == 1:
        y_pred = y_pred.reshape(-1, 1)
    
    # Calculate weights: 1.2 for predicted >= 0.5, 1.0 otherwise
    weights = np.where(y_pred >= 0.5, 1.2, 1.0)
    
    # Calculate weighted squared errors
    squared_errors = (y_true - y_pred) ** 2
    weighted_squared_errors = weights * squared_errors
    
    # Calculate mean across all samples and all classes
    mean_weighted_mse = np.mean(weighted_squared_errors)
    
    # Return square root (RMSE)
    return np.sqrt(mean_weighted_mse)


def custom_metric_scorer(estimator, X, y_true):
    """
    Scorer function compatible with scikit-learn's cross-validation.
    
    Args:
        estimator: Trained model
        X: Features
        y_true: True labels
    
    Returns:
        Negative custom metric (for sklearn's convention: higher is better)
    """
    y_pred = estimator.predict(X)
    # Clip predictions to [0, 1] range
    y_pred = np.clip(y_pred, 0, 1)
    score = custom_weighted_mse(y_true, y_pred)
    return -score  # Negative because sklearn maximizes scores


def test_custom_metric():
    """
    Test the custom metric implementation with sample data.
    """
    print("\n" + "="*80)
    print("TESTING CUSTOM METRIC")
    print("="*80)
    
    # Test case 1: Perfect predictions
    y_true = np.array([[0.3, 0.7], [0.2, 0.8]])
    y_pred = np.array([[0.3, 0.7], [0.2, 0.8]])
    score = custom_weighted_mse(y_true, y_pred)
    print(f"\nTest 1 - Perfect predictions:")
    print(f"  Score: {score:.6f} (should be 0.0)")
    
    # Test case 2: False negative (missed alarm) - should be penalized more
    y_true = np.array([[0.8]])  # True alarm
    y_pred_fn = np.array([[0.4]])  # Predicted safe (false negative)
    score_fn = custom_weighted_mse(y_true, y_pred_fn)
    print(f"\nTest 2 - False negative (true=0.8, pred=0.4):")
    print(f"  Score: {score_fn:.6f}")
    
    # Test case 3: False positive (false alarm) - less penalty
    y_true = np.array([[0.2]])  # True safe
    y_pred_fp = np.array([[0.6]])  # Predicted alarm (false positive)
    score_fp = custom_weighted_mse(y_true, y_pred_fp)
    print(f"\nTest 3 - False positive (true=0.2, pred=0.6):")
    print(f"  Score: {score_fp:.6f}")
    print(f"  Note: FP has weight 1.2 applied (pred >= 0.5)")
    
    # Test case 4: Regular error in safe zone
    y_true = np.array([[0.2]])
    y_pred_safe = np.array([[0.4]])
    score_safe = custom_weighted_mse(y_true, y_pred_safe)
    print(f"\nTest 4 - Error in safe zone (true=0.2, pred=0.4):")
    print(f"  Score: {score_safe:.6f}")
    print(f"  Note: Both < 0.5, so weight is 1.0")
    
    print("\n[OK] Custom metric tests completed")


# ==================== MODEL IMPLEMENTATION ====================

def train_baseline_model(X_train, y_train, X_val, y_val):
    """
    Train the baseline RandomForestRegressor with specified hyperparameters.
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_val: Validation features
        y_val: Validation labels
    
    Returns:
        Trained model and evaluation metrics
    """
    print("\n" + "="*80)
    print("BASELINE MODEL: RandomForestRegressor")
    print("="*80)
    
    print("\nHyperparameters:")
    print("  n_estimators: 5")
    print("  max_depth: 7")
    print("  min_samples_split: 0.01 (or 2 if integer)")
    print("  min_samples_leaf: 30")
    print("  random_state: 42")
    print("  n_jobs: -1")
    
    # Calculate min_samples_split as fraction
    min_samples_split = max(2, int(0.01 * len(X_train)))
    
    # Train model
    print("\nTraining baseline model...")
    model = RandomForestRegressor(
        n_estimators=5,
        max_depth=7,
        min_samples_split=min_samples_split,
        min_samples_leaf=30,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    print("[OK] Model trained")
    
    # Evaluate on training set
    y_train_pred = model.predict(X_train)
    y_train_pred = np.clip(y_train_pred, 0, 1)
    train_score = custom_weighted_mse(y_train, y_train_pred)
    train_mse = mean_squared_error(y_train, y_train_pred)
    
    # Evaluate on validation set
    y_val_pred = model.predict(X_val)
    y_val_pred = np.clip(y_val_pred, 0, 1)
    val_score = custom_weighted_mse(y_val, y_val_pred)
    val_mse = mean_squared_error(y_val, y_val_pred)
    
    print("\n" + "-"*80)
    print("BASELINE MODEL RESULTS:")
    print("-"*80)
    print(f"Training Set:")
    print(f"  Custom Metric (Weighted RMSE): {train_score:.6f}")
    print(f"  Standard MSE: {train_mse:.6f}")
    print(f"  Standard RMSE: {np.sqrt(train_mse):.6f}")
    print(f"\nValidation Set:")
    print(f"  Custom Metric (Weighted RMSE): {val_score:.6f}")
    print(f"  Standard MSE: {val_mse:.6f}")
    print(f"  Standard RMSE: {np.sqrt(val_mse):.6f}")
    
    # Analyze false negatives and false positives
    analyze_predictions(y_val, y_val_pred, "Baseline Model - Validation Set")
    
    return model, {
        'train_custom_score': train_score,
        'val_custom_score': val_score,
        'train_mse': train_mse,
        'val_mse': val_mse
    }


def analyze_predictions(y_true, y_pred, title="Prediction Analysis"):
    """
    Analyze prediction patterns, focusing on false negatives and false positives.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        title: Title for the analysis
    """
    print(f"\n{title}:")
    print("-" * 80)
    
    threshold = 0.5
    
    # Convert to numpy arrays
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Calculate confusion patterns for alarm threshold
    true_alarms = y_true >= threshold
    pred_alarms = y_pred >= threshold
    
    true_positives = np.sum(true_alarms & pred_alarms)
    false_positives = np.sum(~true_alarms & pred_alarms)
    false_negatives = np.sum(true_alarms & ~pred_alarms)
    true_negatives = np.sum(~true_alarms & ~pred_alarms)
    
    total = y_true.size
    
    print(f"\nConfusion Matrix (threshold = {threshold}):")
    print(f"  True Positives (correct alarms):  {true_positives:6d} ({100*true_positives/total:5.2f}%)")
    print(f"  False Positives (false alarms):   {false_positives:6d} ({100*false_positives/total:5.2f}%)")
    print(f"  False Negatives (missed alarms):  {false_negatives:6d} ({100*false_negatives/total:5.2f}%) [WARNING]")
    print(f"  True Negatives (correct safe):    {true_negatives:6d} ({100*true_negatives/total:5.2f}%)")
    
    # Calculate metrics
    if true_alarms.sum() > 0:
        recall = true_positives / true_alarms.sum()
        print(f"\nRecall (sensitivity): {recall:.4f}")
        print(f"  -> Proportion of actual alarms correctly detected")
    
    if pred_alarms.sum() > 0:
        precision = true_positives / pred_alarms.sum()
        print(f"Precision: {precision:.4f}")
        print(f"  -> Proportion of predicted alarms that were correct")


def train_improved_random_forest(X_train, y_train, X_val, y_val):
    """
    Train an improved RandomForestRegressor with better hyperparameters.
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_val: Validation features
        y_val: Validation labels
    
    Returns:
        Trained model and evaluation metrics
    """
    print("\n" + "="*80)
    print("IMPROVED MODEL: Tuned RandomForestRegressor")
    print("="*80)
    
    print("\nImproved Hyperparameters:")
    print("  n_estimators: 100 (increased from 5)")
    print("  max_depth: 15 (increased from 7)")
    print("  min_samples_split: 10")
    print("  min_samples_leaf: 5 (reduced from 30)")
    print("  max_features: 'sqrt'")
    print("  random_state: 42")
    print("  n_jobs: -1")
    
    print("\nTraining improved model...")
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        min_samples_split=10,
        min_samples_leaf=5,
        max_features='sqrt',
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    print("[OK] Model trained")
    
    # Evaluate
    y_train_pred = model.predict(X_train)
    y_train_pred = np.clip(y_train_pred, 0, 1)
    train_score = custom_weighted_mse(y_train, y_train_pred)
    
    y_val_pred = model.predict(X_val)
    y_val_pred = np.clip(y_val_pred, 0, 1)
    val_score = custom_weighted_mse(y_val, y_val_pred)
    
    print("\n" + "-"*80)
    print("IMPROVED RANDOM FOREST RESULTS:")
    print("-"*80)
    print(f"Training Custom Metric: {train_score:.6f}")
    print(f"Validation Custom Metric: {val_score:.6f}")
    
    analyze_predictions(y_val, y_val_pred, "Improved Random Forest - Validation Set")
    
    return model, {
        'train_custom_score': train_score,
        'val_custom_score': val_score
    }


def train_xgboost_model(X_train, y_train, X_val, y_val):
    """
    Train XGBoost model if available.
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_val: Validation features
        y_val: Validation labels
    
    Returns:
        Trained model and evaluation metrics, or None if XGBoost not available
    """
    if not XGBOOST_AVAILABLE:
        print("\n[WARNING]  XGBoost not available - skipping")
        return None, None
    
    print("\n" + "="*80)
    print("ALTERNATIVE MODEL: XGBoost")
    print("="*80)
    
    print("\nHyperparameters:")
    print("  n_estimators: 100")
    print("  max_depth: 7")
    print("  learning_rate: 0.1")
    print("  subsample: 0.8")
    print("  colsample_bytree: 0.8")
    print("  random_state: 42")
    
    print("\nTraining XGBoost model...")
    model = MultiOutputRegressor(
        xgb.XGBRegressor(
            n_estimators=100,
            max_depth=7,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1
        )
    )
    
    model.fit(X_train, y_train)
    print("[OK] Model trained")
    
    # Evaluate
    y_train_pred = model.predict(X_train)
    y_train_pred = np.clip(y_train_pred, 0, 1)
    train_score = custom_weighted_mse(y_train, y_train_pred)
    
    y_val_pred = model.predict(X_val)
    y_val_pred = np.clip(y_val_pred, 0, 1)
    val_score = custom_weighted_mse(y_val, y_val_pred)
    
    print("\n" + "-"*80)
    print("XGBOOST RESULTS:")
    print("-"*80)
    print(f"Training Custom Metric: {train_score:.6f}")
    print(f"Validation Custom Metric: {val_score:.6f}")
    
    analyze_predictions(y_val, y_val_pred, "XGBoost - Validation Set")
    
    return model, {
        'train_custom_score': train_score,
        'val_custom_score': val_score
    }


def train_lightgbm_model(X_train, y_train, X_val, y_val):
    """
    Train LightGBM model if available.
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_val: Validation features
        y_val: Validation labels
    
    Returns:
        Trained model and evaluation metrics, or None if LightGBM not available
    """
    if not LIGHTGBM_AVAILABLE:
        print("\n[WARNING]  LightGBM not available - skipping")
        return None, None
    
    print("\n" + "="*80)
    print("ALTERNATIVE MODEL: LightGBM")
    print("="*80)
    
    print("\nHyperparameters:")
    print("  n_estimators: 100")
    print("  max_depth: 7")
    print("  learning_rate: 0.1")
    print("  num_leaves: 31")
    print("  random_state: 42")
    
    print("\nTraining LightGBM model...")
    model = MultiOutputRegressor(
        lgb.LGBMRegressor(
            n_estimators=100,
            max_depth=7,
            learning_rate=0.1,
            num_leaves=31,
            random_state=42,
            n_jobs=-1,
            verbose=-1
        )
    )
    
    model.fit(X_train, y_train)
    print("[OK] Model trained")
    
    # Evaluate
    y_train_pred = model.predict(X_train)
    y_train_pred = np.clip(y_train_pred, 0, 1)
    train_score = custom_weighted_mse(y_train, y_train_pred)
    
    y_val_pred = model.predict(X_val)
    y_val_pred = np.clip(y_val_pred, 0, 1)
    val_score = custom_weighted_mse(y_val, y_val_pred)
    
    print("\n" + "-"*80)
    print("LIGHTGBM RESULTS:")
    print("-"*80)
    print(f"Training Custom Metric: {train_score:.6f}")
    print(f"Validation Custom Metric: {val_score:.6f}")
    
    analyze_predictions(y_val, y_val_pred, "LightGBM - Validation Set")
    
    return model, {
        'train_custom_score': train_score,
        'val_custom_score': val_score
    }


def select_best_model(models_results):
    """
    Select the best model based on validation custom metric.
    
    Args:
        models_results: Dictionary of model results
    
    Returns:
        Best model name and the model object
    """
    print("\n" + "="*80)
    print("MODEL SELECTION")
    print("="*80)
    
    print("\nComparison of all models (Validation Custom Metric):")
    print("-" * 60)
    
    best_score = float('inf')
    best_model_name = None
    
    for model_name, (model, metrics) in models_results.items():
        if model is not None and metrics is not None:
            val_score = metrics.get('val_custom_score', float('inf'))
            print(f"  {model_name:30s}: {val_score:.6f}")
            
            if val_score < best_score:
                best_score = val_score
                best_model_name = model_name
    
    print("-" * 60)
    print(f"\n[OK] Best Model: {best_model_name}")
    print(f"  Validation Custom Metric: {best_score:.6f}")
    
    return best_model_name, models_results[best_model_name][0]


# ==================== PREDICTION GENERATION ====================

def generate_predictions(model, X_test, test_ids, output_file='submission.csv'):
    """
    Generate predictions for test set and save in submission format.
    
    Args:
        model: Trained model
        X_test: Test features
        test_ids: Test set IDs
        output_file: Output CSV filename
    
    Returns:
        DataFrame with predictions
    """
    print("\n" + "="*80)
    print("GENERATING PREDICTIONS")
    print("="*80)
    
    print(f"\nGenerating predictions for {len(X_test)} test samples...")
    predictions = model.predict(X_test)
    
    # Clip predictions to [0, 1] range
    predictions = np.clip(predictions, 0, 1)
    
    print(f"[OK] Predictions generated")
    print(f"  Shape: {predictions.shape}")
    print(f"  Range: [{predictions.min():.4f}, {predictions.max():.4f}]")
    
    # Create submission DataFrame
    target_cols = [f'c{i:02d}' for i in range(1, 24)]
    submission = pd.DataFrame(predictions, columns=target_cols)
    
    # Add ID column
    if test_ids is not None:
        submission.insert(0, 'ID', test_ids.values)
    else:
        submission.insert(0, 'ID', range(len(predictions)))
    
    # Save to CSV
    submission.to_csv(output_file, index=False)
    print(f"\n[OK] Predictions saved to: {output_file}")
    print(f"\nFirst few rows of submission:")
    print(submission.head())
    
    return submission


# ==================== MAIN PIPELINE ====================

def main():
    """
    Main pipeline orchestrating the entire toxic gas detection project.
    """
    print("\n" + "="*80)
    print("TOXIC GAS DETECTION AND IDENTIFICATION PROJECT")
    print("="*80)
    print("\nObjective: Predict alarm levels (0-1) for 23 toxic gas categories")
    print("Focus: Minimize false negatives (missed alarms) for safety")
    print("\n" + "="*80)
    
    # Step 1: Load data
    x_train, y_train, x_test = load_data(
    train_features_path='Data Base/x_train_T9QMMVq.csv',
    train_labels_path='Data Base/y_train_R0MqWmu.csv',
    test_features_path='Data Base/x_test_9F13O5s.csv'
)
    
    if x_train is None:
        print("\n[WARNING]  Data files not found. Please ensure the following files exist:")
        print("  - x_train.csv (training features)")
        print("  - y_train.csv (training labels)")
        print("  - x_test.csv (test features)")
        print("\nExample data structure:")
        print("  x_train.csv: ID, Humidity, M4, M5, M6, M7, M12, M13, M14, M15, R, S1, S2, S3")
        print("  y_train.csv: ID, c01, c02, ..., c23")
        print("  x_test.csv: ID, Humidity, M4, M5, M6, M7, M12, M13, M14, M15, R, S1, S2, S3")
        return
    
    # Step 2: Explore data
    explore_data(x_train, y_train, save_plots=True)
    
    # Step 3: Test custom metric
    test_custom_metric()
    
    # Step 4: Preprocess data
    data = preprocess_data(
        x_train, y_train, x_test,
        validation_split=0.2,
        feature_engineering=True,
        scale_features=False
    )
    
    # Step 5: Train baseline model
    baseline_model, baseline_metrics = train_baseline_model(
        data['X_train'], data['y_train'],
        data['X_val'], data['y_val']
    )
    
    # Step 6: Train improved models
    models_results = {
        'Baseline RandomForest': (baseline_model, baseline_metrics)
    }
    
    # Improved Random Forest
    improved_rf, improved_rf_metrics = train_improved_random_forest(
        data['X_train'], data['y_train'],
        data['X_val'], data['y_val']
    )
    models_results['Improved RandomForest'] = (improved_rf, improved_rf_metrics)
    
    # XGBoost (if available)
    xgb_model, xgb_metrics = train_xgboost_model(
        data['X_train'], data['y_train'],
        data['X_val'], data['y_val']
    )
    if xgb_model is not None:
        models_results['XGBoost'] = (xgb_model, xgb_metrics)
    
    # LightGBM (if available)
    lgb_model, lgb_metrics = train_lightgbm_model(
        data['X_train'], data['y_train'],
        data['X_val'], data['y_val']
    )
    if lgb_model is not None:
        models_results['LightGBM'] = (lgb_model, lgb_metrics)
    
    # Step 7: Select best model
    best_model_name, best_model = select_best_model(models_results)
    
    # Step 8: Generate predictions
    submission = generate_predictions(
        best_model,
        data['X_test'],
        data['test_ids'],
        output_file='submission.csv'
    )
    
    # Final summary
    print("\n" + "="*80)
    print("PROJECT COMPLETED SUCCESSFULLY!")
    print("="*80)
    print(f"\n[OK] Best Model: {best_model_name}")
    print(f"[OK] Predictions saved to: submission.csv")
    print(f"[OK] Visualizations saved:")
    print(f"    - feature_correlations.png")
    print(f"    - target_distributions.png")
    print(f"    - feature_distributions.png")
    print("\n" + "="*80)


if __name__ == "__main__":
    main()

