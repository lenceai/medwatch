import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

# Generate synthetic data
X, y = make_classification(
    n_samples=1000,
    n_features=13,
    n_informative=10,
    n_redundant=3,
    n_classes=3,
    random_state=42
)

# Convert to DataFrame
X_df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(13)])

# Convert target to one-hot encoding for the three classes
y_onehot = np.zeros((len(y), 3))
for i, val in enumerate(y):
    y_onehot[i, val] = 1

# Create target DataFrame with correct column names
y_df = pd.DataFrame(
    y_onehot,
    columns=['less_than_30day', 'more_than_30day', 'not_readmitted']
)

# Split into train and test
train_size = int(0.8 * len(X_df))
X_train = X_df[:train_size]
y_train = y_df[:train_size]
X_test = X_df[train_size:]
y_test = y_df[train_size:]

# Combine features and targets
train_data = pd.concat([X_train, y_train], axis=1)
test_data = pd.concat([X_test, y_test], axis=1)

# Save to files
train_data.to_csv('output/features/dia_eng_data/train.csv', index=False)
test_data.to_csv('output/features/dia_eng_data/test.csv', index=False)

print("Test data generated successfully!") 