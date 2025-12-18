import pandas as pd

# Define all mappings
column_names = ['CheckingStatus', 'Duration', 'CreditHistory', 'Purpose', 
                'CreditAmount', 'SavingsAccount', 'EmploymentDuration', 
                'InstallmentRate', 'PersonalStatusSex', 'OtherDebtors',
                'ResidenceSince', 'Property', 'Age', 'OtherInstallmentPlans',
                'Housing', 'ExistingCredits', 'Job', 'NumDependents',
                'Telephone', 'ForeignWorker', 'Risk']

# Load raw data
df = pd.read_csv('german.data', sep=' ', header=None, names=column_names)

# Decode checking account
checking_map = {'A11': 'little', 'A12': 'moderate', 'A13': 'rich', 'A14': 'NA'}
df['CheckingStatus'] = df['CheckingStatus'].map(checking_map)

# Decode savings
savings_map = {'A61': 'little', 'A62': 'moderate', 'A63': 'quite rich', 
               'A64': 'rich', 'A65': 'NA'}
df['SavingsAccount'] = df['SavingsAccount'].map(savings_map)

# Decode purpose
purpose_map = {'A40': 'new car', 'A41': 'used car', 'A42': 'furniture/equipment',
               'A43': 'radio/TV', 'A44': 'domestic appliances', 'A45': 'repairs',
               'A46': 'education', 'A48': 'retraining', 'A49': 'business', 
               'A410': 'others'}
df['Purpose'] = df['Purpose'].map(purpose_map)

# Decode housing
housing_map = {'A151': 'rent', 'A152': 'own', 'A153': 'free'}
df['Housing'] = df['Housing'].map(housing_map)

# Extract Sex from PersonalStatusSex
sex_map = {'A91': 'male', 'A92': 'female', 'A93': 'male', 'A94': 'male', 'A95': 'female'}
df['Sex'] = df['PersonalStatusSex'].map(sex_map)

# Decode job
job_map = {'A171': 0, 'A172': 1, 'A173': 2, 'A174': 3}
df['Job'] = df['Job'].map(job_map)

# Remap target
df['Risk'] = df['Risk'].map({1: 0, 2: 1})  # 0=good, 1=bad

# Save decoded data
df.to_csv('decoded_german_credit.csv', index=False)
