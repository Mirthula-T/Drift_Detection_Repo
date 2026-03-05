"""
Threshold Estimation Module
This module estimates the threshold for drift detection using validation data.
"""

import numpy as np
from sklearn.model_selection import train_test_split
from utils.frechet_distance import compute_frechet_distance
from typing import Dict, Tuple


class ThresholdEstimator:
    """
    Threshold estimator that determines the threshold for drift detection
    based on validation data distances.
    """
    
    def __init__(self, k_factor=2.0):
        """
        Initialize the threshold estimator.
        
        Args:
            k_factor (float): Factor to multiply std by (controls sensitivity)
        """
        self.k_factor = k_factor
        self.threshold = None
        self.stats = {}
        
    def estimate_threshold_batch(self, baseline_mean: np.ndarray, 
                                baseline_cov: np.ndarray,
                                validation_embeddings: np.ndarray,
                                n_splits=5) -> Tuple[float, Dict]:
        """
        Estimate threshold for batch-level drift detection.
        
        Args:
            baseline_mean (np.ndarray): Mean vector of baseline distribution
            baseline_cov (np.ndarray): Covariance matrix of baseline distribution
            validation_embeddings (np.ndarray): Validation embeddings
            n_splits (int): Number of splits for cross-validation
            
        Returns:
            Tuple[float, Dict]: Estimated threshold and statistics
        """
        distances = []
        
        # Split validation data into chunks to simulate streaming
        chunk_size = max(10, len(validation_embeddings) // n_splits)
        
        for i in range(0, len(validation_embeddings), chunk_size):
            chunk = validation_embeddings[i:i+chunk_size]
            
            if len(chunk) < 2:  # Need at least 2 samples for covariance
                continue
                
            # Compute statistics for this chunk
            chunk_mean = np.mean(chunk, axis=0)
            chunk_cov = np.cov(chunk.T)
            
            if chunk_cov.ndim == 1:
                chunk_cov = np.diag(chunk_cov)
            
            # Add regularization
            reg_param = 1e-6
            chunk_cov = chunk_cov + reg_param * np.eye(chunk_cov.shape[0])
            baseline_cov_reg = baseline_cov + reg_param * np.eye(baseline_cov.shape[0])
            
            # Compute Fréchet distance
            dist = compute_frechet_distance(baseline_mean, baseline_cov_reg, 
                                         chunk_mean, chunk_cov)
            distances.append(dist)
        
        if len(distances) == 0:
            raise ValueError("Not enough validation data to estimate threshold")
        
        distances = np.array(distances)
        mean_dist = np.mean(distances)
        std_dist = np.std(distances)
        
        threshold = mean_dist + self.k_factor * std_dist
        
        stats = {
            'distances': distances,
            'mean_distance': mean_dist,
            'std_distance': std_dist,
            'min_distance': np.min(distances),
            'max_distance': np.max(distances),
            'n_samples': len(distances)
        }
        
        return threshold, stats
    
    def estimate_threshold_per_label(self, baseline_stats: Dict[int, Dict],
                                    validation_embeddings: np.ndarray,
                                    validation_labels: np.ndarray) -> Tuple[Dict[int, float], Dict]:
        """
        Estimate threshold for per-label drift detection.
        
        Args:
            baseline_stats (Dict): Baseline stats per label
            validation_embeddings (np.ndarray): Validation embeddings
            validation_labels (np.ndarray): Validation labels
            
        Returns:
            Tuple[Dict[int, float], Dict]: Estimated thresholds per label and statistics
        """
        label_thresholds = {}
        label_stats = {}
        
        unique_labels = np.unique(list(baseline_stats.keys()))
        
        for label in unique_labels:
            if label not in validation_labels:
                continue
                
            # Get validation embeddings for this label
            label_mask = validation_labels == label
            label_validation_embeddings = validation_embeddings[label_mask]
            
            if len(label_validation_embeddings) < 2:
                continue
            
            # Get baseline stats for this label
            baseline_mean = baseline_stats[label]['mean']
            baseline_cov = baseline_stats[label]['covariance']
            
            # Split validation data for this label
            chunk_size = max(10, len(label_validation_embeddings) // 5)
            distances = []
            
            for i in range(0, len(label_validation_embeddings), chunk_size):
                chunk = label_validation_embeddings[i:i+chunk_size]
                
                if len(chunk) < 2:
                    continue
                    
                # Compute statistics for this chunk
                chunk_mean = np.mean(chunk, axis=0)
                chunk_cov = np.cov(chunk.T)
                
                if chunk_cov.ndim == 1:
                    chunk_cov = np.diag(chunk_cov)
                
                # Add regularization
                reg_param = 1e-6
                chunk_cov = chunk_cov + reg_param * np.eye(chunk_cov.shape[0])
                baseline_cov_reg = baseline_cov + reg_param * np.eye(baseline_cov.shape[0])
                
                # Compute Fréchet distance
                dist = compute_frechet_distance(baseline_mean, baseline_cov_reg, 
                                             chunk_mean, chunk_cov)
                distances.append(dist)
            
            if len(distances) > 0:
                distances = np.array(distances)
                mean_dist = np.mean(distances)
                std_dist = np.std(distances)
                
                threshold = mean_dist + self.k_factor * std_dist
                
                label_thresholds[label] = threshold
                label_stats[label] = {
                    'distances': distances,
                    'mean_distance': mean_dist,
                    'std_distance': std_dist,
                    'n_samples': len(distances)
                }
        
        return label_thresholds, label_stats
    
    def fit(self, baseline_stats: Dict, validation_embeddings: np.ndarray,
            validation_labels: np.ndarray = None):
        """
        Fit the threshold estimator.
        
        Args:
            baseline_stats (Dict): Baseline statistics
            validation_embeddings (np.ndarray): Validation embeddings
            validation_labels (np.ndarray): Validation labels (optional)
        """
        # Estimate batch threshold
        batch_mean = baseline_stats['batch']['mean']
        batch_cov = baseline_stats['batch']['covariance']
        
        self.threshold, self.stats['batch'] = self.estimate_threshold_batch(
            batch_mean, batch_cov, validation_embeddings
        )
        
        # Estimate per-label thresholds if labels provided
        if validation_labels is not None and 'per_label' in baseline_stats:
            self.per_label_thresholds, self.stats['per_label'] = \
                self.estimate_threshold_per_label(
                    baseline_stats['per_label'],
                    validation_embeddings,
                    validation_labels
                )
    
    def get_thresholds(self) -> Dict:
        """
        Get the estimated thresholds.
        
        Returns:
            Dict: Thresholds for different modes
        """
        result = {'batch': self.threshold}
        if hasattr(self, 'per_label_thresholds'):
            result['per_label'] = self.per_label_thresholds
        return result


def generate_synthetic_validation(n_samples=500, n_features=512, n_classes=5):
    """
    Generate synthetic validation data similar to baseline.
    
    Args:
        n_samples (int): Number of samples
        n_features (int): Number of features
        n_classes (int): Number of classes
        
    Returns:
        tuple: (embeddings, labels)
    """
    np.random.seed(123)
    
    # Generate validation embeddings (similar to baseline but with slight variation)
    embeddings = np.random.randn(n_samples, n_features).astype(np.float32)
    
    # Add some correlation structure
    for i in range(min(10, n_features)):
        embeddings[:, i] += 0.3 * np.random.randn(n_samples)
    
    # Generate labels
    labels = np.random.randint(0, n_classes, n_samples)
    
    return embeddings, labels


if __name__ == "__main__":
    # Example usage
    print("Generating synthetic validation data...")
    val_embeddings, val_labels = generate_synthetic_validation()
    
    print(f"Validation embeddings shape: {val_embeddings.shape}")
    print(f"Validation labels shape: {val_labels.shape}")
    
    # Load baseline stats (assuming they exist)
    # For demo purposes, we'll create mock baseline stats
    mock_baseline_stats = {
        'batch': {
            'mean': np.zeros(512),
            'covariance': np.eye(512) + 0.1 * np.random.randn(512, 512),
            'n_samples': 1000
        },
        'per_label': {
            0: {'mean': np.zeros(512), 'covariance': np.eye(512), 'n_samples': 200},
            1: {'mean': np.ones(512)*0.5, 'covariance': np.eye(512), 'n_samples': 200},
            2: {'mean': np.ones(512)*(-0.3), 'covariance': np.eye(512), 'n_samples': 200},
            3: {'mean': np.ones(512)*0.2, 'covariance': np.eye(512), 'n_samples': 200},
            4: {'mean': np.ones(512)*(-0.1), 'covariance': np.eye(512), 'n_samples': 200}
        }
    }
    
    # Create threshold estimator
    estimator = ThresholdEstimator(k_factor=2.0)
    
    # Fit thresholds
    estimator.fit(mock_baseline_stats, val_embeddings, val_labels)
    
    # Get thresholds
    thresholds = estimator.get_thresholds()
    
    print(f"\nEstimated batch threshold: {thresholds['batch']:.4f}")
    
    if 'per_label' in thresholds:
        print("Per-label thresholds:")
        for label, thresh in thresholds['per_label'].items():
            print(f"  Label {label}: {thresh:.4f}")