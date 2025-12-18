"""
preprocess.py
=============
Complete preprocessing pipeline for German Credit Risk Dataset
- Handles missing values
- Encodes categorical features
- Train-test split
- Feature scaling
- SMOTE balancing
- Saves all preprocessed data

Author: [Your Name]
Date: December 18, 2025
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

# ==============================================================================
# CONFIGURATION
# ==============================================================================
INPUT_FILE = 'dataset_with_target.csv'
TEST_SIZE = 0.2
RANDOM_STATE = 42
SMOTE_STRATEGY = 'auto'

# Output files
OUTPUT_DIR = 'preprocessed_data/'
import os
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==============================================================================
# 1. LOAD DATA
# ==============================================================================
print("="*70)
print(" CREDIT RISK PREPROCESSING PIPELINE")
print("="*70)
print(f"\n[Step 1/7] Loading data from {INPUT_FILE}...")

df = pd.read_csv(INPUT_FILE)
print(f"✅ Loaded {len(df)} samples with {len(df.columns)} columns")
print(f"\nColumns: {df.columns.tolist()}")

# Initial data inspection
print(f"\nDataset shape: {df.shape}")
print(f"\nMissing values:")
print(df.isnull().sum())
print(f"\nTarget distribution:\n{df['Risk'].value_counts()}")

# ==============================================================================
# 2. HANDLE MISSING VALUES
# ==============================================================================
print(f"\n[Step 2/7] Handling missing values...")

# Count missing values before
missing_before = df.isnull().sum().sum()
print(f"Total missing values before: {missing_before}")

# Strategy: Fill categorical missing values with 'unknown'
# Rationale: Missing bank account info is itself a risk signal
df['Saving accounts'].fillna('unknown', inplace=True)
df['Checking account'].fillna('unknown', inplace=True)

# Verify no missing values remain
missing_after = df.isnull().sum().sum()
print(f"Total missing values after: {missing_after}")

if missing_after == 0:
    print("✅ All missing values handled successfully")
else:
    print(f"⚠️  Warning: {missing_after} missing values remain!")
    print(df.isnull().sum())

# ==============================================================================
# 3. ENCODE CATEGORICAL FEATURES
# ==============================================================================
print(f"\n[Step 3/7] Encoding categorical features...")

# Save original column count
cols_before = len(df.columns)

# 3.1 Ordinal Encoding (for features with natural order)
# Saving accounts: unknown < little < moderate < quite rich < rich
saving_mapping = {
    'unknown': 0,
    'little': 1,
    'moderate': 2,
    'quite rich': 3,
    'rich': 4
}
df['Saving accounts'] = df['Saving accounts'].map(saving_mapping)
print(f"✅ Encoded 'Saving accounts' (ordinal): {saving_mapping}")

# Checking account: unknown < little < moderate < rich
checking_mapping = {
    'unknown': 0,
    'little': 1,
    'moderate': 2,
    'rich': 3
}
df['Checking account'] = df['Checking account'].map(checking_mapping)
print(f"✅ Encoded 'Checking account' (ordinal): {checking_mapping}")

# 3.2 Binary Encoding
# Sex: female=0, male=1
sex_mapping = {'female': 0, 'male': 1}
df['Sex'] = df['Sex'].map(sex_mapping)
print(f"✅ Encoded 'Sex' (binary): {sex_mapping}")

# 3.3 One-Hot Encoding (for nominal features without order)
# Housing: own, rent, free
# Purpose: car, radio/TV, education, furniture/equipment, etc.
df = pd.get_dummies(df, columns=['Housing', 'Purpose'], drop_first=True)
print(f"✅ One-hot encoded 'Housing' and 'Purpose'")

# Report encoding results
cols_after = len(df.columns)
print(f"\nFeatures before encoding: {cols_before}")
print(f"Features after encoding: {cols_after}")
print(f"New features created: {cols_after - cols_before}")

# ==============================================================================
# 4. SEPARATE FEATURES AND TARGET
# ==============================================================================
print(f"\n[Step 4/7] Separating features and target...")

# Target variable
y = df['Risk'].copy()

# Features (all columns except Risk)
X = df.drop('Risk', axis=1)

# Save feature names for later use (SHAP, visualization)
feature_names = X.columns.tolist()

print(f"✅ Features (X): {X.shape}")
print(f"✅ Target (y): {y.shape}")
print(f"\nFeature names ({len(feature_names)}):")
for i, name in enumerate(feature_names, 1):
    print(f"  {i:2d}. {name}")

# ==============================================================================
# 5. TRAIN-TEST SPLIT
# ==============================================================================
print(f"\n[Step 5/7] Splitting data (train={1-TEST_SIZE:.0%}, test={TEST_SIZE:.0%})...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y  # Maintain class distribution in both sets
)

print(f"✅ Training set: {X_train.shape}")
print(f"✅ Test set: {X_test.shape}")

# Show class distribution
print(f"\nClass distribution:")
print(f"  Training:   {dict(y_train.value_counts().sort_index())}")
print(f"  Test:       {dict(y_test.value_counts().sort_index())}")

# ==============================================================================
# 6. FEATURE SCALING
# ==============================================================================
print(f"\n[Step 6/7] Scaling features (StandardScaler)...")

# Initialize scaler
scaler = StandardScaler()

# Fit on training data ONLY (prevent data leakage)
X_train_scaled = scaler.fit_transform(X_train)

# Transform test data using training scaler
X_test_scaled = scaler.transform(X_test)

# Convert back to DataFrames to preserve feature names
X_train_scaled = pd.DataFrame(X_train_scaled, columns=feature_names)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=feature_names)

print(f"✅ Scaled training set: mean={X_train_scaled.mean().mean():.6f}, std={X_train_scaled.std().mean():.6f}")
print(f"✅ Scaled test set: mean={X_test_scaled.mean().mean():.6f}, std={X_test_scaled.std().mean():.6f}")

# ==============================================================================
# 7. APPLY SMOTE (ONLY ON TRAINING DATA)
# ==============================================================================
print(f"\n[Step 7/7] Applying SMOTE to balance training data...")

print(f"\nBefore SMOTE:")
print(f"  Training samples: {len(X_train_scaled)}")
print(f"  Class distribution: {dict(y_train.value_counts().sort_index())}")

# Initialize SMOTE
smote = SMOTE(random_state=RANDOM_STATE, sampling_strategy=SMOTE_STRATEGY)

# Apply SMOTE to training data only
X_train_balanced, y_train_balanced = smote.fit_resample(X_train_scaled, y_train)

print(f"\nAfter SMOTE:")
print(f"  Training samples: {len(X_train_balanced)}")
print(f"  Class distribution: {dict(pd.Series(y_train_balanced).value_counts().sort_index())}")

# Calculate oversampling statistics
minority_class_before = y_train.value_counts().min()
minority_class_after = pd.Series(y_train_balanced).value_counts().min()
synthetic_samples = minority_class_after - minority_class_before

print(f"\n✅ Generated {synthetic_samples} synthetic samples")
print(f"✅ Training set is now balanced (50/50)")

# ==============================================================================
# 8. SAVE PREPROCESSED DATA
# ==============================================================================
print(f"\n[Step 8/8] Saving preprocessed data...")

# Save numpy arrays (for model training)
np.save(f'{OUTPUT_DIR}X_train_balanced.npy', X_train_balanced)
np.save(f'{OUTPUT_DIR}y_train_balanced.npy', y_train_balanced)
np.save(f'{OUTPUT_DIR}X_test_scaled.npy', X_test_scaled)
np.save(f'{OUTPUT_DIR}y_test.npy', y_test)

print(f"✅ Saved: X_train_balanced.npy ({X_train_balanced.shape})")
print(f"✅ Saved: y_train_balanced.npy ({y_train_balanced.shape})")
print(f"✅ Saved: X_test_scaled.npy ({X_test_scaled.shape})")
print(f"✅ Saved: y_test.npy ({y_test.shape})")

# Save feature names (for SHAP interpretation)
with open(f'{OUTPUT_DIR}feature_names.txt', 'w') as f:
    f.write('\n'.join(feature_names))
print(f"✅ Saved: feature_names.txt ({len(feature_names)} features)")

# Save scaler (for future predictions)
with open(f'{OUTPUT_DIR}scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print(f"✅ Saved: scaler.pkl")

# Save encoding mappings (for documentation)
encodings = {
    'saving_accounts': saving_mapping,
    'checking_account': checking_mapping,
    'sex': sex_mapping
}
with open(f'{OUTPUT_DIR}encodings.pkl', 'wb') as f:
    pickle.dump(encodings, f)
print(f"✅ Saved: encodings.pkl")

# ==============================================================================
# 9. SUMMARY REPORT
# ==============================================================================
print("\n" + "="*70)
print(" PREPROCESSING COMPLETE")
print("="*70)

print(f"\n📊 Summary Statistics:")
print(f"  Original dataset:        {len(df)} samples, {len(df.columns)} features")
print(f"  Final features:          {len(feature_names)} features")
print(f"  Training samples:        {len(X_train_balanced)} (after SMOTE)")
print(f"  Test samples:            {len(X_test_scaled)} (original split)")
print(f"  Class balance (train):   50/50 (balanced)")
print(f"  Class balance (test):    {y_test.value_counts()[0]}/{y_test.value_counts()[1]} (imbalanced)")

print(f"\n📁 Output Files (in '{OUTPUT_DIR}'):")
print(f"  1. X_train_balanced.npy    - Balanced training features")
print(f"  2. y_train_balanced.npy    - Balanced training labels")
print(f"  3. X_test_scaled.npy       - Test features (scaled)")
print(f"  4. y_test.npy              - Test labels")
print(f"  5. feature_names.txt       - Feature name list")
print(f"  6. scaler.pkl              - Fitted StandardScaler")
print(f"  7. encodings.pkl           - Categorical encoding mappings")

print(f"\n🚀 Next Steps:")
print(f"  1. Run 'python implementation_pipeline.py' to train models")
print(f"  2. Models will use data from '{OUTPUT_DIR}'")
print(f"  3. SHAP analysis will use saved feature names")

print("\n✅ Preprocessing pipeline completed successfully!")
print("="*70 + "\n")
