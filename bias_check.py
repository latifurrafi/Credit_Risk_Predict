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
