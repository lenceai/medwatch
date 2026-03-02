#!/usr/bin/env python3

import joblib
import pandas as pd
import numpy as np

# Load model
model = joblib.load('output/training/best_dia_eng_data_model.joblib')
print('Model type:', type(model))
print('Model:', model)

# Load test data
df = pd.read_csv('output/features/dia_eng_data/test.csv')
feature_names = ['number_inpatient', 'total_visits', 'discharge_disposition_id', 'time_in_hospital', 'age_numeric', 'number_diagnoses', 'num_medications']
X = df[feature_names]

# Get predictions and probabilities
predictions = model.predict(X)
probabilities = model.predict_proba(X)

print('\nPrediction distribution:')
unique, counts = np.unique(predictions, return_counts=True)
for u, c in zip(unique, counts):
    print(f'  Class {u}: {c} samples ({c/len(predictions)*100:.2f}%)')

print('\nProbability statistics:')
print(f'  Class 0 prob - mean: {probabilities[:, 0].mean():.4f}, std: {probabilities[:, 0].std():.4f}')
print(f'  Class 1 prob - mean: {probabilities[:, 1].mean():.4f}, std: {probabilities[:, 1].std():.4f}')
print(f'  Min class 1 prob: {probabilities[:, 1].min():.4f}')
print(f'  Max class 1 prob: {probabilities[:, 1].max():.4f}')

# Check true target distribution
y_true = df['less_than_30day'].values
print('\nTrue target distribution:')
unique, counts = np.unique(y_true, return_counts=True)
for u, c in zip(unique, counts):
    print(f'  Class {u}: {c} samples ({c/len(y_true)*100:.2f}%)')

# Analyze threshold
print('\nThreshold analysis:')
thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
for thresh in thresholds:
    pred_thresh = (probabilities[:, 1] >= thresh).astype(int)
    pos_count = np.sum(pred_thresh)
    print(f'  Threshold {thresh}: {pos_count} positive predictions ({pos_count/len(pred_thresh)*100:.2f}%)') 