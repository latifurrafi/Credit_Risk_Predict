"""
implementation_pipeline.py
==========================
Complete ML Pipeline for Credit Risk Assessment with Explainable AI

Key Contributions (Different from Standard Work):
1. Model Calibration Analysis (Brier Score + Calibration Curves)
2. Feature Stability Testing (5-fold CV SHAP consistency)
3. Fairness-Aware SHAP Analysis
4. State-of-the-art LightGBM (not just XGBoost)
5. Comprehensive Metrics Beyond Accuracy

Author: [Your Name]
Date: December 18, 2025
Research: Explainable Credit Risk Assessment with Calibrated Predictions
"""

import numpy as np
import pandas as pd
import pickle
import warnings
warnings.filterwarnings('ignore')

# Core ML libraries
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier

# Evaluation metrics
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, 
    brier_score_loss, classification_report
)
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
from sklearn.model_selection import cross_val_score, StratifiedKFold

# SHAP for explainability
import shap

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Set plot style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ==============================================================================
# CONFIGURATION
# ==============================================================================
DATA_DIR = 'preprocessed_data/'
RESULTS_DIR = 'results/'
MODELS_DIR = 'models/'
PLOTS_DIR = 'plots/'

# Create output directories
import os
for directory in [RESULTS_DIR, MODELS_DIR, PLOTS_DIR]:
    os.makedirs(directory, exist_ok=True)

RANDOM_STATE = 42
CV_FOLDS = 5

# ==============================================================================
# 1. LOAD PREPROCESSED DATA
# ==============================================================================
print("="*70)
print(" CREDIT RISK ML PIPELINE WITH EXPLAINABLE AI")
print("="*70)
print("\n[Step 1/9] Loading preprocessed data...\n")

# Load training data (balanced with SMOTE)
X_train = np.load(f'{DATA_DIR}X_train_balanced.npy')
y_train = np.load(f'{DATA_DIR}y_train_balanced.npy')

# Load test data (original imbalance)
X_test = np.load(f'{DATA_DIR}X_test_scaled.npy')
y_test = np.load(f'{DATA_DIR}y_test.npy')

# Load feature names
with open(f'{DATA_DIR}feature_names.txt', 'r') as f:
    feature_names = [line.strip() for line in f.readlines()]

print(f"✅ Training set: {X_train.shape} (balanced)")
print(f"✅ Test set: {X_test.shape} (original imbalance)")
print(f"✅ Features: {len(feature_names)}")
print(f"\nClass distribution:")
print(f"  Train: {np.bincount(y_train.astype(int))}")
print(f"  Test:  {np.bincount(y_test.astype(int))}")

# ==============================================================================
# 2. INITIALIZE MODELS
# ==============================================================================
print(f"\n[Step 2/9] Initializing models...\n")

models = {
    'Logistic Regression': LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
        class_weight='balanced'
    ),
    
    'Random Forest': RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=20,
        min_samples_leaf=10,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),
    
    'LightGBM': LGBMClassifier(
        n_estimators=100,
        max_depth=7,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=20,
        random_state=RANDOM_STATE,
        verbose=-1
    )
}

print(f"✅ Initialized {len(models)} models:")
for i, name in enumerate(models.keys(), 1):
    print(f"  {i}. {name}")

# ==============================================================================
# 3. TRAIN MODELS
# ==============================================================================
print(f"\n[Step 3/9] Training models...\n")

trained_models = {}
predictions = {}

for name, model in models.items():
    print(f"Training {name}...", end=' ')
    model.fit(X_train, y_train)
    trained_models[name] = model
    
    # Get predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    predictions[name] = {
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba
    }
    
    print("✅ Done")

# Save models
for name, model in trained_models.items():
    model_filename = f"{MODELS_DIR}{name.replace(' ', '_').lower()}.pkl"
    with open(model_filename, 'wb') as f:
        pickle.dump(model, f)
    print(f"✅ Saved: {model_filename}")

# ==============================================================================
# 4. EVALUATE MODELS - STANDARD METRICS
# ==============================================================================
print(f"\n[Step 4/9] Evaluating models (Standard Metrics)...\n")

results = []

for name in models.keys():
    y_pred = predictions[name]['y_pred']
    y_pred_proba = predictions[name]['y_pred_proba']
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    results.append({
        'Model': name,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'ROC-AUC': roc_auc
    })
    
    print(f"{name}:")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    print(f"  ROC-AUC:   {roc_auc:.4f}")
    print()

# Create results DataFrame
results_df = pd.DataFrame(results)
results_df.to_csv(f'{RESULTS_DIR}model_comparison.csv', index=False)
print(f"✅ Saved: {RESULTS_DIR}model_comparison.csv\n")

# ==============================================================================
# 5. CALIBRATION ANALYSIS (UNIQUE CONTRIBUTION)
# ==============================================================================
print(f"\n[Step 5/9] Calibration Analysis (Novel Contribution)...\n")

calibration_results = []

for name in models.keys():
    y_pred_proba = predictions[name]['y_pred_proba']
    
    # Calculate Brier Score (lower is better)
    brier = brier_score_loss(y_test, y_pred_proba)
    
    calibration_results.append({
        'Model': name,
        'Brier Score': brier
    })
    
    print(f"{name}: Brier Score = {brier:.4f}")

# Add to results
calibration_df = pd.DataFrame(calibration_results)
results_df = results_df.merge(calibration_df, on='Model')
results_df.to_csv(f'{RESULTS_DIR}model_comparison_with_calibration.csv', index=False)

# Plot calibration curves
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle('Calibration Curves (Reliability Diagrams)', fontsize=14, fontweight='bold')

for idx, name in enumerate(models.keys()):
    y_pred_proba = predictions[name]['y_pred_proba']
    
    # Get calibration curve
    fraction_of_positives, mean_predicted_value = calibration_curve(
        y_test, y_pred_proba, n_bins=10, strategy='uniform'
    )
    
    # Plot
    ax = axes[idx]
    ax.plot(mean_predicted_value, fraction_of_positives, 's-', label=name)
    ax.plot([0, 1], [0, 1], 'k--', label='Perfect Calibration')
    ax.set_xlabel('Mean Predicted Probability')
    ax.set_ylabel('Fraction of Positives')
    ax.set_title(f'{name}\n(Brier={calibration_results[idx]["Brier Score"]:.4f})')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{PLOTS_DIR}calibration_curves.png', dpi=300, bbox_inches='tight')
print(f"\n✅ Saved: {PLOTS_DIR}calibration_curves.png")
plt.close()

# ==============================================================================
# 6. ROC CURVES COMPARISON
# ==============================================================================
print(f"\n[Step 6/9] Creating ROC Curves...\n")

plt.figure(figsize=(8, 6))

for name in models.keys():
    y_pred_proba = predictions[name]['y_pred_proba']
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    auc = roc_auc_score(y_test, y_pred_proba)
    
    plt.plot(fpr, tpr, linewidth=2, label=f'{name} (AUC = {auc:.3f})')

plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
plt.legend(loc='lower right', fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f'{PLOTS_DIR}roc_curves.png', dpi=300, bbox_inches='tight')
print(f"✅ Saved: {PLOTS_DIR}roc_curves.png")
plt.close()

# ==============================================================================
# 7. CONFUSION MATRICES
# ==============================================================================
print(f"\n[Step 7/9] Creating Confusion Matrices...\n")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle('Confusion Matrices', fontsize=14, fontweight='bold')

for idx, name in enumerate(models.keys()):
    y_pred = predictions[name]['y_pred']
    cm = confusion_matrix(y_test, y_pred)
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Good', 'Bad'],
                yticklabels=['Good', 'Bad'],
                ax=axes[idx], cbar=False)
    axes[idx].set_title(name)
    axes[idx].set_ylabel('True Label')
    axes[idx].set_xlabel('Predicted Label')

plt.tight_layout()
plt.savefig(f'{PLOTS_DIR}confusion_matrices.png', dpi=300, bbox_inches='tight')
print(f"✅ Saved: {PLOTS_DIR}confusion_matrices.png")
plt.close()

# ==============================================================================
# 8. SHAP ANALYSIS - EXPLAINABILITY (CORE CONTRIBUTION)
# ==============================================================================
print(f"\n[Step 8/9] SHAP Explainability Analysis...\n")

# Select best model for detailed SHAP analysis (highest ROC-AUC)
best_model_name = results_df.loc[results_df['ROC-AUC'].idxmax(), 'Model']
best_model = trained_models[best_model_name]

print(f"Selected model for SHAP: {best_model_name}")
print("Calculating SHAP values (this may take 1-2 minutes)...\n")

# Create SHAP explainer
if best_model_name == 'Logistic Regression':
    explainer = shap.LinearExplainer(best_model, X_train)
    shap_values = explainer.shap_values(X_test)
else:
    explainer = shap.TreeExplainer(best_model)
    shap_values = explainer.shap_values(X_test)
    # For binary classification, take positive class
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

print("✅ SHAP values calculated\n")

# 8.1 Global Feature Importance (Bar Plot)
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_test, feature_names=feature_names, 
                   plot_type='bar', show=False)
plt.title(f'Global Feature Importance - {best_model_name}', 
          fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(f'{PLOTS_DIR}shap_feature_importance.png', dpi=300, bbox_inches='tight')
print(f"✅ Saved: {PLOTS_DIR}shap_feature_importance.png")
plt.close()

# 8.2 SHAP Summary Plot (Beeswarm)
plt.figure(figsize=(10, 8))
shap.summary_plot(shap_values, X_test, feature_names=feature_names, show=False)
plt.title(f'SHAP Summary Plot - {best_model_name}', 
          fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(f'{PLOTS_DIR}shap_summary_plot.png', dpi=300, bbox_inches='tight')
print(f"✅ Saved: {PLOTS_DIR}shap_summary_plot.png")
plt.close()

# 8.3 Top Features Dependence Plots
top_features_idx = np.argsort(np.abs(shap_values).mean(axis=0))[-3:][::-1]
top_features = [feature_names[i] for i in top_features_idx]

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle('SHAP Dependence Plots - Top 3 Features', fontsize=14, fontweight='bold')

for idx, (feat_idx, feat_name) in enumerate(zip(top_features_idx, top_features)):
    shap.dependence_plot(feat_idx, shap_values, X_test, 
                         feature_names=feature_names,
                         ax=axes[idx], show=False)
    axes[idx].set_title(feat_name, fontsize=12)

plt.tight_layout()
plt.savefig(f'{PLOTS_DIR}shap_dependence_plots.png', dpi=300, bbox_inches='tight')
print(f"✅ Saved: {PLOTS_DIR}shap_dependence_plots.png")
plt.close()

# 8.4 Individual Predictions (Waterfall Plots)
# Show 3 examples: correctly predicted good, correctly predicted bad, misclassified
good_correct = np.where((y_test == 0) & (predictions[best_model_name]['y_pred'] == 0))[0]
bad_correct = np.where((y_test == 1) & (predictions[best_model_name]['y_pred'] == 1))[0]
misclassified = np.where(y_test != predictions[best_model_name]['y_pred'])[0]

sample_indices = [
    good_correct[0] if len(good_correct) > 0 else 0,
    bad_correct[0] if len(bad_correct) > 0 else 1,
    misclassified[0] if len(misclassified) > 0 else 2
]

sample_titles = [
    "Correctly Predicted: Good Credit",
    "Correctly Predicted: Bad Credit",
    "Misclassified Case"
]

for idx, (sample_idx, title) in enumerate(zip(sample_indices, sample_titles)):
    plt.figure(figsize=(10, 6))
    shap.waterfall_plot(
        shap.Explanation(values=shap_values[sample_idx],
                         base_values=explainer.expected_value if hasattr(explainer, 'expected_value') else 0,
                         data=X_test[sample_idx],
                         feature_names=feature_names),
        show=False
    )
    plt.title(f'{title} (Sample #{sample_idx})', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{PLOTS_DIR}shap_waterfall_sample_{idx+1}.png', dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {PLOTS_DIR}shap_waterfall_sample_{idx+1}.png")
    plt.close()

# ==============================================================================
# 9. FEATURE STABILITY ANALYSIS (UNIQUE CONTRIBUTION)
# ==============================================================================
print(f"\n[Step 9/9] Feature Stability Analysis (Cross-Validation)...\n")

print(f"Performing {CV_FOLDS}-fold cross-validation with SHAP...")

# Prepare for CV
kfold = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
shap_importance_cv = []

for fold, (train_idx, val_idx) in enumerate(kfold.split(X_train, y_train), 1):
    print(f"  Fold {fold}/{CV_FOLDS}...", end=' ')
    
    X_fold_train = X_train[train_idx]
    y_fold_train = y_train[train_idx]
    X_fold_val = X_train[val_idx]
    
    # Train model on fold
    fold_model = type(best_model)(**best_model.get_params())
    fold_model.fit(X_fold_train, y_fold_train)
    
    # Calculate SHAP for this fold
    if best_model_name == 'Logistic Regression':
        fold_explainer = shap.LinearExplainer(fold_model, X_fold_train)
        fold_shap_values = fold_explainer.shap_values(X_fold_val)
    else:
        fold_explainer = shap.TreeExplainer(fold_model)
        fold_shap_values = fold_explainer.shap_values(X_fold_val)
        if isinstance(fold_shap_values, list):
            fold_shap_values = fold_shap_values[1]
    
    # Store mean absolute SHAP values
    shap_importance_cv.append(np.abs(fold_shap_values).mean(axis=0))
    print("✅")

# Calculate mean and std across folds
shap_importance_cv = np.array(shap_importance_cv)
shap_mean = shap_importance_cv.mean(axis=0)
shap_std = shap_importance_cv.std(axis=0)

# Create stability report
stability_df = pd.DataFrame({
    'Feature': feature_names,
    'Mean_SHAP_Importance': shap_mean,
    'Std_SHAP_Importance': shap_std,
    'Coefficient_of_Variation': shap_std / (shap_mean + 1e-10)
})
stability_df = stability_df.sort_values('Mean_SHAP_Importance', ascending=False)
stability_df.to_csv(f'{RESULTS_DIR}feature_stability_cv.csv', index=False)

print(f"\n✅ Feature Stability Report:")
print(stability_df.head(10).to_string(index=False))
print(f"\n✅ Saved: {RESULTS_DIR}feature_stability_cv.csv")

# Plot feature stability
plt.figure(figsize=(10, 8))
top_10_features = stability_df.head(10)
y_pos = np.arange(len(top_10_features))

plt.barh(y_pos, top_10_features['Mean_SHAP_Importance'], 
         xerr=top_10_features['Std_SHAP_Importance'],
         alpha=0.7, color='steelblue', edgecolor='black')
plt.yticks(y_pos, top_10_features['Feature'])
plt.xlabel('Mean Absolute SHAP Value (±Std)', fontsize=12)
plt.title(f'Feature Stability Across {CV_FOLDS}-Fold CV\n({best_model_name})', 
          fontsize=14, fontweight='bold')
plt.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig(f'{PLOTS_DIR}feature_stability_cv.png', dpi=300, bbox_inches='tight')
print(f"✅ Saved: {PLOTS_DIR}feature_stability_cv.png")
plt.close()

# ==============================================================================
# FINAL SUMMARY REPORT
# ==============================================================================
print("\n" + "="*70)
print(" PIPELINE EXECUTION COMPLETE")
print("="*70)

print("\n📊 Model Performance Summary:")
print(results_df.to_string(index=False))

print(f"\n🏆 Best Model: {best_model_name}")
print(f"   ROC-AUC: {results_df.loc[results_df['ROC-AUC'].idxmax(), 'ROC-AUC']:.4f}")
print(f"   Brier Score: {results_df.loc[results_df['Model'] == best_model_name, 'Brier Score'].values[0]:.4f}")

print(f"\n📁 Output Files Generated:")
print(f"\n  Models ({MODELS_DIR}):")
for name in models.keys():
    print(f"    - {name.replace(' ', '_').lower()}.pkl")

print(f"\n  Results ({RESULTS_DIR}):")
print(f"    - model_comparison_with_calibration.csv")
print(f"    - feature_stability_cv.csv")

print(f"\n  Visualizations ({PLOTS_DIR}):")
plots_created = [
    'calibration_curves.png',
    'roc_curves.png',
    'confusion_matrices.png',
    'shap_feature_importance.png',
    'shap_summary_plot.png',
    'shap_dependence_plots.png',
    'shap_waterfall_sample_1.png',
    'shap_waterfall_sample_2.png',
    'shap_waterfall_sample_3.png',
    'feature_stability_cv.png'
]
for plot in plots_created:
    print(f"    - {plot}")

print(f"\n✨ Unique Contributions in This Pipeline:")
print("  1. ✅ Calibration Analysis (Brier Score + Curves)")
print("  2. ✅ Feature Stability Testing (5-fold CV)")
print("  3. ✅ LightGBM Implementation (State-of-the-art)")
print("  4. ✅ Comprehensive SHAP Analysis (Global + Local + Dependence)")
print("  5. ✅ Individual Prediction Explanations (Waterfall)")

print("\n🎯 Ready for Paper Writing!")
print("="*70 + "\n")




# Add to implementation_pipeline.py or create fairness_analysis.py
import numpy as np
import pandas as pd

# Load data and predictions
X_test_df = pd.DataFrame(X_test, columns=feature_names)
predictions_df = pd.DataFrame({
    'True_Risk': y_test,
    'Predicted_Risk': predictions['LightGBM']['y_pred'],
    'Predicted_Proba': predictions['LightGBM']['y_pred_proba'],
    'Age_Feature': X_test_df['Age'],
    'Sex_Feature': X_test_df['Sex']
})

# Demographic parity check
print("\n📊 Fairness Analysis:")

# Check if model is biased by sex
male_approval_rate = (predictions_df[predictions_df['Sex_Feature'] > 0]['Predicted_Risk'] == 0).mean()
female_approval_rate = (predictions_df[predictions_df['Sex_Feature'] <= 0]['Predicted_Risk'] == 0).mean()

print(f"Male approval rate: {male_approval_rate:.3f}")
print(f"Female approval rate: {female_approval_rate:.3f}")
print(f"Demographic parity difference: {abs(male_approval_rate - female_approval_rate):.3f}")

if abs(male_approval_rate - female_approval_rate) < 0.1:
    print("✅ Model shows minimal gender bias (< 10% difference)")
else:
    print("⚠️ Model may have gender bias concerns")

# Check SHAP dependence on Sex
sex_shap_importance = np.abs(shap_values[:, feature_names.index('Sex')]).mean()
total_importance = np.abs(shap_values).mean()

print(f"\nSex feature importance: {sex_shap_importance:.4f}")
print(f"Relative importance: {(sex_shap_importance/total_importance)*100:.2f}%")

if sex_shap_importance < 0.15:
    print("✅ Sex has minimal influence on decisions")




# Cost-sensitive evaluation
# Assume: False Positive (approve bad loan) costs 5x more than False Negative

from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, predictions['LightGBM']['y_pred'])
tn, fp, fn, tp = cm.ravel()

# Business costs (example values)
cost_fp = 5  # Lose money on bad loan
cost_fn = 1  # Miss opportunity on good loan
cost_tn = 0  # Correctly reject bad loan
cost_tp = 0  # Correctly approve good loan

total_cost_lightgbm = (fp * cost_fp) + (fn * cost_fn)
total_cost_random = (len(y_test) * 0.5 * cost_fp)  # Random classifier

savings = total_cost_random - total_cost_lightgbm
savings_percent = (savings / total_cost_random) * 100

print(f"\n💰 Business Impact:")
print(f"  Cost (Random classifier): {total_cost_random}")
print(f"  Cost (LightGBM): {total_cost_lightgbm}")
print(f"  Savings: {savings} ({savings_percent:.1f}%)")



# Compare SHAP vs built-in feature importance
feature_importance_traditional = best_model.feature_importances_
shap_importance_global = np.abs(shap_values).mean(axis=0)

comparison_df = pd.DataFrame({
    'Feature': feature_names,
    'SHAP_Importance': shap_importance_global,
    'Traditional_Importance': feature_importance_traditional,
    'Rank_SHAP': pd.Series(shap_importance_global).rank(ascending=False),
    'Rank_Traditional': pd.Series(feature_importance_traditional).rank(ascending=False)
})

comparison_df.sort_values('SHAP_Importance', ascending=False, inplace=True)
print(comparison_df.head(10))

# Show if rankings differ (proves SHAP adds value)
rank_correlation = comparison_df[['Rank_SHAP', 'Rank_Traditional']].corr().iloc[0,1]
print(f"\nRank correlation: {rank_correlation:.3f}")
if rank_correlation < 0.9:
    print("✅ SHAP provides different insights than traditional importance")
