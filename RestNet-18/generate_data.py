"""
Data Generation Script for DRIFTLENS
Generates sample datasets for the concept drift detection system.
"""

import numpy as np
import pandas as pd
import os


def generate_baseline_dataset(n_samples=1000, n_features=512, n_classes=5):
    """
    Generate a baseline dataset with multiple classes.
    
    Args:
        n_samples (int): Number of samples
        n_features (int): Number of features
        n_classes (int): Number of classes
        
    Returns:
        tuple: (features_df, labels_df)
    """
    np.random.seed(42)
    
    # Generate features with some structure
    features = np.random.randn(n_samples, n_features).astype(np.float32)
    
    # Add some correlation structure to make it more realistic
    for i in range(min(10, n_features)):
        features[:, i] += 0.5 * np.random.randn(n_samples)
    
    # Generate labels
    labels = np.random.randint(0, n_classes, n_samples)
    
    # Create DataFrames
    feature_cols = [f'feature_{i}' for i in range(n_features)]
    features_df = pd.DataFrame(features, columns=feature_cols)
    
    labels_df = pd.DataFrame({'label': labels})
    
    return features_df, labels_df


def generate_stream_dataset(n_samples=1500, n_features=512, n_classes=5, 
                           drift_point=1000, drift_magnitude=0.8):
    """
    Generate a streaming dataset with concept drift.
    
    Args:
        n_samples (int): Number of samples
        n_features (int): Number of features
        n_classes (int): Number of classes
        drift_point (int): Point where drift occurs
        drift_magnitude (float): Magnitude of drift
        
    Returns:
        tuple: (features_df, labels_df)
    """
    np.random.seed(123)
    
    # Generate initial features
    features = np.random.randn(n_samples, n_features).astype(np.float32)
    
    # Add some structure
    for i in range(min(10, n_features)):
        features[:, i] += 0.3 * np.random.randn(n_samples)
    
    # Generate labels
    labels = np.random.randint(0, n_classes, n_samples)
    
    # Introduce drift after drift_point
    if drift_point < n_samples:
        # Shift the distribution after drift point
        drift_shift = drift_magnitude * np.random.randn(1, n_features)
        features[drift_point:] += drift_shift.astype(np.float32)
    
    # Create DataFrames
    feature_cols = [f'feature_{i}' for i in range(n_features)]
    features_df = pd.DataFrame(features, columns=feature_cols)
    
    labels_df = pd.DataFrame({'label': labels})
    
    return features_df, labels_df


def main():
    """Generate sample datasets."""
    print("Generating sample datasets for DRIFTLENS...")
    
    # Create data directory if it doesn't exist
    os.makedirs('data', exist_ok=True)
    
    # Generate baseline dataset
    print("Generating baseline dataset...")
    baseline_features, baseline_labels = generate_baseline_dataset()
    
    # Combine features and labels
    baseline_df = pd.concat([baseline_features, baseline_labels], axis=1)
    baseline_df.to_csv('data/baseline_dataset.csv', index=False)
    print(f"Baseline dataset saved: {baseline_df.shape}")
    
    # Generate stream dataset with drift
    print("Generating stream dataset with drift...")
    stream_features, stream_labels = generate_stream_dataset()
    
    # Combine features and labels
    stream_df = pd.concat([stream_features, stream_labels], axis=1)
    stream_df.to_csv('data/stream_dataset.csv', index=False)
    print(f"Stream dataset saved: {stream_df.shape}")
    
    # Print dataset info
    print("\nDataset Information:")
    print(f"- Baseline dataset: {baseline_df.shape[0]} samples, {baseline_df.shape[1]-1} features")
    print(f"- Stream dataset: {stream_df.shape[0]} samples, {stream_df.shape[1]-1} features")
    print(f"- Classes: {len(baseline_labels['label'].unique())}")
    print(f"- Drift introduced after sample {1000} with magnitude {0.8}")
    
    # Show sample of data
    print("\nSample of baseline dataset:")
    print(baseline_df.head())
    
    print("\nSample of stream dataset:")
    print(stream_df.head())


if __name__ == "__main__":
    main()