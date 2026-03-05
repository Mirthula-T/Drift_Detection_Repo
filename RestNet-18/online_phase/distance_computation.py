"""
Distance Computation Module
This module computes Fréchet distances between baseline and window distributions.
"""

import numpy as np
from utils.frechet_distance import compute_frechet_distance
from typing import Dict, List, Tuple, Optional


class DistanceComputer:
    """
    Distance computer that calculates Fréchet distances between distributions.
    """
    
    def __init__(self):
        """
        Initialize the distance computer.
        """
        pass
    
    def compute_batch_distance(self, baseline_mean: np.ndarray,
                              baseline_cov: np.ndarray,
                              window_mean: np.ndarray,
                              window_cov: np.ndarray) -> float:
        """
        Compute Fréchet distance between baseline and window distributions.
        
        Args:
            baseline_mean (np.ndarray): Mean vector of baseline distribution
            baseline_cov (np.ndarray): Covariance matrix of baseline distribution
            window_mean (np.ndarray): Mean vector of window distribution
            window_cov (np.ndarray): Covariance matrix of window distribution
            
        Returns:
            float: Fréchet distance
        """
        return compute_frechet_distance(baseline_mean, baseline_cov, 
                                      window_mean, window_cov)
    
    def compute_per_label_distances(self, baseline_stats: Dict[int, Dict],
                                   window_per_label_stats: Dict[int, Dict]) -> Dict[int, float]:
        """
        Compute Fréchet distances for each label.
        
        Args:
            baseline_stats (Dict): Baseline statistics per label
            window_per_label_stats (Dict): Window statistics per label
            
        Returns:
            Dict: Dictionary mapping labels to their distances
        """
        distances = {}
        
        for label in baseline_stats:
            if label in window_per_label_stats:
                baseline_mean = baseline_stats[label]['mean']
                baseline_cov = baseline_stats[label]['covariance']
                window_mean = window_per_label_stats[label]['mean']
                window_cov = window_per_label_stats[label]['covariance']
                
                dist = compute_frechet_distance(baseline_mean, baseline_cov,
                                              window_mean, window_cov)
                distances[label] = dist
        
        return distances
    
    def compute_all_distances(self, baseline_stats: Dict,
                             window_stats: Dict,
                             window_per_label_stats: Optional[Dict] = None) -> Dict:
        """
        Compute all relevant distances.
        
        Args:
            baseline_stats (Dict): Baseline statistics
            window_stats (Dict): Current window statistics
            window_per_label_stats (Dict, optional): Per-label window statistics
            
        Returns:
            Dict: All computed distances
        """
        results = {}
        
        # Compute batch distance
        baseline_mean = baseline_stats['batch']['mean']
        baseline_cov = baseline_stats['batch']['covariance']
        
        results['batch_distance'] = self.compute_batch_distance(
            baseline_mean, baseline_cov,
            window_stats['mean'], window_stats['covariance']
        )
        
        # Compute per-label distances if available
        if window_per_label_stats and 'per_label' in baseline_stats:
            results['per_label_distances'] = self.compute_per_label_distances(
                baseline_stats['per_label'],
                window_per_label_stats
            )
        
        return results


def aggregate_distance_history(distance_history: List[Dict], 
                             window_size: int = 10) -> Dict[str, List]:
    """
    Aggregate distance history for smoothing and trend analysis.
    
    Args:
        distance_history (List[Dict]): List of distance results over time
        window_size (int): Size of aggregation window
        
    Returns:
        Dict: Aggregated distances over time
    """
    if not distance_history:
        return {'batch_distances': [], 'timestamps': []}
    
    batch_distances = [item['batch_distance'] for item in distance_history]
    timestamps = list(range(len(batch_distances)))
    
    # Smooth the distances
    smoothed_distances = []
    for i in range(len(batch_distances)):
        start_idx = max(0, i - window_size + 1)
        end_idx = i + 1
        smoothed_val = np.mean(batch_distances[start_idx:end_idx])
        smoothed_distances.append(smoothed_val)
    
    results = {
        'batch_distances': batch_distances,
        'smoothed_distances': smoothed_distances,
        'timestamps': timestamps
    }
    
    # Add per-label history if available
    if 'per_label_distances' in distance_history[0]:
        all_labels = set()
        for item in distance_history:
            all_labels.update(item.get('per_label_distances', {}).keys())
        
        per_label_history = {}
        for label in all_labels:
            label_distances = []
            for item in distance_history:
                label_dist = item.get('per_label_distances', {}).get(label, np.nan)
                label_distances.append(label_dist)
            
            per_label_history[label] = label_distances
        
        results['per_label_distances'] = per_label_history
    
    return results


def detect_drift_points(distances: List[float], threshold: float, 
                      consecutive_count: int = 3) -> List[int]:
    """
    Detect drift points based on threshold crossing.
    
    Args:
        distances (List[float]): List of distances over time
        threshold (float): Threshold for drift detection
        consecutive_count (int): Number of consecutive points above threshold
        
    Returns:
        List[int]: Indices where drift is detected
    """
    drift_points = []
    consecutive_above = 0
    
    for i, dist in enumerate(distances):
        if dist > threshold:
            consecutive_above += 1
            if consecutive_above >= consecutive_count:
                drift_points.append(i)
        else:
            consecutive_above = 0
    
    return drift_points


if __name__ == "__main__":
    # Example usage
    print("Testing distance computation...")
    
    # Create mock baseline and window statistics
    np.random.seed(789)
    
    # Mock baseline stats
    baseline_stats = {
        'batch': {
            'mean': np.random.randn(512),
            'covariance': np.eye(512) + 0.01 * np.random.randn(512, 512)
        },
        'per_label': {
            0: {'mean': np.random.randn(512), 'covariance': np.eye(512)},
            1: {'mean': np.random.randn(512), 'covariance': np.eye(512)}
        }
    }
    
    # Mock window stats (slightly different to show distance)
    window_stats = {
        'mean': baseline_stats['batch']['mean'] + 0.1 * np.random.randn(512),
        'covariance': baseline_stats['batch']['covariance'],
        'n_samples': 50
    }
    
    window_per_label_stats = {
        0: {'mean': baseline_stats['per_label'][0]['mean'] + 0.1 * np.random.randn(512),
            'covariance': baseline_stats['per_label'][0]['covariance']},
        1: {'mean': baseline_stats['per_label'][1]['mean'] + 0.1 * np.random.randn(512),
            'covariance': baseline_stats['per_label'][1]['covariance']}
    }
    
    # Create distance computer
    distance_comp = DistanceComputer()
    
    # Compute distances
    distances = distance_comp.compute_all_distances(
        baseline_stats, window_stats, window_per_label_stats
    )
    
    print(f"Batch distance: {distances['batch_distance']:.4f}")
    
    if 'per_label_distances' in distances:
        print("Per-label distances:")
        for label, dist in distances['per_label_distances'].items():
            print(f"  Label {label}: {dist:.4f}")
    
    # Test drift detection
    mock_distances = [0.5, 0.6, 0.7, 1.2, 1.3, 1.4, 0.8, 0.9, 1.5, 1.6, 1.7, 0.4]
    threshold = 1.0
    drift_points = detect_drift_points(mock_distances, threshold, consecutive_count=2)
    
    print(f"\nMock distances: {mock_distances}")
    print(f"Threshold: {threshold}")
    print(f"Detected drift points: {drift_points}")