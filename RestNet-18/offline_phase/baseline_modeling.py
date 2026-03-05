"""
Baseline Modeling Module
This module implements the offline phase of the DRIFTLENS system,
which creates baseline Gaussian distributions for normal data.
"""

import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
import pickle
import os
from typing import Dict, List, Tuple, Union


class BaselineModeler:
    """
    Baseline modeler that creates Gaussian distributions from baseline data.
    """
    
    def __init__(self, method='gaussian'):
        """
        Initialize the baseline modeler.
        
        Args:
            method (str): Method for modeling ('gaussian' or 'gmm')
        """
        self.method = method
        self.baseline_stats = {}
        self.label_models = {}
        self.scaler = StandardScaler()
        
    def fit_baseline_batch(self, embeddings: np.ndarray) -> Dict[str, Union[np.ndarray, float]]:
        """
        Fit a baseline distribution for a batch of embeddings.
        
        Args:
            embeddings (np.ndarray): Embeddings of shape (n_samples, n_features)
            
        Returns:
            Dict: Dictionary containing mean vector and covariance matrix
        """
        # Normalize embeddings
        normalized_embeddings = self.scaler.fit_transform(embeddings)
        
        # Calculate mean and covariance
        mean_vector = np.mean(normalized_embeddings, axis=0)
        cov_matrix = np.cov(normalized_embeddings.T)
        
        # Handle edge case where covariance matrix might be singular
        if cov_matrix.ndim == 1:
            cov_matrix = np.diag(cov_matrix)
        
        # Add small regularization to diagonal to ensure positive definiteness
        reg_param = 1e-6
        cov_matrix = cov_matrix + reg_param * np.eye(cov_matrix.shape[0])
        
        baseline_stats = {
            'mean': mean_vector,
            'covariance': cov_matrix,
            'n_samples': len(embeddings),
            'embedding_dim': embeddings.shape[1]
        }
        
        return baseline_stats
    
    def fit_per_label_baseline(self, embeddings: np.ndarray, labels: np.ndarray) -> Dict[int, Dict]:
        """
        Fit baseline distributions for each label/class.
        
        Args:
            embeddings (np.ndarray): Embeddings of shape (n_samples, n_features)
            labels (np.ndarray): Labels of shape (n_samples,)
            
        Returns:
            Dict: Dictionary mapping each label to its baseline statistics
        """
        normalized_embeddings = self.scaler.fit_transform(embeddings)
        unique_labels = np.unique(labels)
        
        per_label_stats = {}
        
        for label in unique_labels:
            mask = labels == label
            label_embeddings = normalized_embeddings[mask]
            
            if len(label_embeddings) > 0:
                mean_vector = np.mean(label_embeddings, axis=0)
                cov_matrix = np.cov(label_embeddings.T)
                
                # Handle edge case where covariance matrix might be singular
                if cov_matrix.ndim == 1:
                    cov_matrix = np.diag(cov_matrix)
                
                # Add regularization
                reg_param = 1e-6
                cov_matrix = cov_matrix + reg_param * np.eye(cov_matrix.shape[0])
                
                per_label_stats[label] = {
                    'mean': mean_vector,
                    'covariance': cov_matrix,
                    'n_samples': len(label_embeddings)
                }
        
        return per_label_stats
    
    def save_baseline(self, baseline_stats: Dict, filepath: str):
        """
        Save baseline statistics to disk.
        
        Args:
            baseline_stats (Dict): Baseline statistics dictionary
            filepath (str): Path to save the baseline
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(baseline_stats, f)
    
    def load_baseline(self, filepath: str) -> Dict:
        """
        Load baseline statistics from disk.
        
        Args:
            filepath (str): Path to load the baseline from
            
        Returns:
            Dict: Loaded baseline statistics
        """
        with open(filepath, 'rb') as f:
            return pickle.load(f)
    
    def fit(self, embeddings: np.ndarray, labels: np.ndarray = None):
        """
        Fit baseline models for both batch and per-label data.
        
        Args:
            embeddings (np.ndarray): Embeddings of shape (n_samples, n_features)
            labels (np.ndarray): Labels of shape (n_samples,) or None
        """
        # Fit batch baseline
        self.baseline_stats['batch'] = self.fit_baseline_batch(embeddings)
        
        # Fit per-label baseline if labels are provided
        if labels is not None:
            self.baseline_stats['per_label'] = self.fit_per_label_baseline(embeddings, labels)
    
    def get_baseline_stats(self) -> Dict:
        """
        Get the fitted baseline statistics.
        
        Returns:
            Dict: Baseline statistics
        """
        return self.baseline_stats


def generate_synthetic_baseline(n_samples=1000, n_features=512, n_classes=5):
    """
    Generate synthetic baseline data for demonstration purposes.
    
    Args:
        n_samples (int): Number of samples
        n_features (int): Number of features
        n_classes (int): Number of classes
        
    Returns:
        tuple: (embeddings, labels)
    """
    np.random.seed(42)
    
    # Generate baseline embeddings with some structure
    embeddings = np.random.randn(n_samples, n_features).astype(np.float32)
    
    # Add some correlation structure to make it more realistic
    for i in range(min(10, n_features)):
        embeddings[:, i] += 0.5 * np.random.randn(n_samples)
    
    # Generate labels
    labels = np.random.randint(0, n_classes, n_samples)
    
    return embeddings, labels


if __name__ == "__main__":
    # Example usage
    print("Generating synthetic baseline data...")
    baseline_embeddings, baseline_labels = generate_synthetic_baseline()
    
    print(f"Baseline embeddings shape: {baseline_embeddings.shape}")
    print(f"Baseline labels shape: {baseline_labels.shape}")
    
    # Create baseline modeler
    modeler = BaselineModeler()
    
    # Fit baseline models
    modeler.fit(baseline_embeddings, baseline_labels)
    
    # Get baseline stats
    baseline_stats = modeler.get_baseline_stats()
    
    print("\nBatch baseline stats:")
    print(f"Mean vector shape: {baseline_stats['batch']['mean'].shape}")
    print(f"Covariance matrix shape: {baseline_stats['batch']['covariance'].shape}")
    print(f"Number of samples: {baseline_stats['batch']['n_samples']}")
    
    print(f"\nPer-label baseline stats for {len(baseline_stats['per_label'])} classes")
    for label, stats in baseline_stats['per_label'].items():
        print(f"Class {label}: {stats['n_samples']} samples")
    
    # Save baseline
    modeler.save_baseline(baseline_stats, 'data/baseline_stats.pkl')
    print("\nBaseline saved to data/baseline_stats.pkl")