import pandas as pd

# Load your clean CSV
df = pd.read_csv('dataset.csv', index_col=0)

# Load raw file to extract target only
raw_data = pd.read_csv('german.data', sep=' ', header=None)
target = raw_data.iloc[:, -1]  # Last column is target

# Add target to your clean data
df['Risk'] = target.map({1: 0, 2: 1})  # Remap: 1→Good(0), 2→Bad(1)

# Save combined file
df.to_csv('dataset_with_target.csv', index=False)
print("✅ Target column added!")
