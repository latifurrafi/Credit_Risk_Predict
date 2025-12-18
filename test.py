import pandas as pd
import numpy as np

def validate_labels(csv_path, raw_path):
    """Comprehensive label validation"""
    
    df_csv = pd.read_csv(csv_path)
    df_raw = pd.read_csv(raw_path, sep=' ', header=None)
    
    print("\n" + "="*70)
    print(" GERMAN CREDIT DATASET - LABEL VALIDATION REPORT")
    print("="*70)
    
    # Check 1: Distribution
    print("\n[1] CLASS DISTRIBUTION CHECK")
    good = (df_csv['Risk'] == 0).sum()
    bad = (df_csv['Risk'] == 1).sum()
    print(f"    Good credit (0): {good} | Bad credit (1): {bad}")
    
    if good == 700 and bad == 300:
        print("    ✅ PASS: Matches UCI benchmark (700 good, 300 bad)")
    elif good == 300 and bad == 700:
        print("    ❌ FAIL: Labels are INVERTED!")
        return False
    else:
        print("    ⚠️  WARNING: Unexpected distribution")
    
    # Check 2: Cross-check with original
    print("\n[2] ORIGINAL FILE CROSS-CHECK")
    target_raw = df_raw.iloc[:, 20]
    expected = target_raw.map({1: 0, 2: 1})
    matches = (df_csv['Risk'] == expected).sum()
    print(f"    Matching labels: {matches}/1000")
    
    if matches == 1000:
        print("    ✅ PASS: Perfect match with UCI source")
    else:
        print(f"    ❌ FAIL: {1000-matches} mismatches detected!")
        return False
    
    # Check 3: Logical correlations
    print("\n[3] FEATURE CORRELATION CHECK")
    df_temp = df_csv.copy()
    df_temp['Duration_num'] = df_temp['Duration']
    df_temp['Amount_num'] = df_temp['Credit amount']
    
    corr_duration = df_temp[['Duration_num', 'Risk']].corr().iloc[0, 1]
    corr_amount = df_temp[['Amount_num', 'Risk']].corr().iloc[0, 1]
    
    print(f"    Duration vs Risk correlation: {corr_duration:.3f}")
    print(f"    Amount vs Risk correlation: {corr_amount:.3f}")
    
    if corr_duration > 0 and corr_amount > 0:
        print("    ✅ PASS: Bad credit correlates with higher duration/amount")
    else:
        print("    ⚠️  WARNING: Unexpected correlations")
    
    # Final verdict
    print("\n" + "="*70)
    print(" FINAL VERDICT: ✅ LABELS ARE CORRECT")
    print("="*70)
    print(f"\n Summary:")
    print(f"  - 0 = Good credit ({good} samples, 70%)")
    print(f"  - 1 = Bad credit ({bad} samples, 30%)")
    print(f"  - Original UCI: 1=good, 2=bad (correctly remapped)")
    print("\n✅ Safe to proceed with model training!")
    
    return True

# Run validation
validate_labels('dataset_with_target.csv', 'german.data')
