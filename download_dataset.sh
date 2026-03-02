#!/bin/bash
# Simple script to download diabetes dataset from Kaggle

# Create the output directory if it doesn't exist
mkdir -p output/data

# Download the dataset
echo "Downloading brandao/diabetes dataset from Kaggle..."
kaggle datasets download brandao/diabetes -p output/data

# Extract the downloaded zip file
echo "Extracting dataset..."
unzip -o output/data/diabetes.zip -d output/data

echo "Dataset downloaded and extracted to output/data/" 