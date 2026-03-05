"""
Window Modeling Module
This module implements the online phase of the DRIFTLENS system,
which models streaming data distributions using sliding windows.
"""

import numpy as np
from collections import deque
from typing import Dict, List, Tuple, Optional
import warnings


class WindowModeler:
    """
    Window modeler that maintains sliding window statistics for streaming data.
    """
    
    def __init__(self, window_size: int = 100, min_samples: int = 10):
        """
        Initialize the window modeler.
        
        Args:
            window_size (int): Size of the sliding window
            min_samples (int): Minimum number of samples required for statistics
        """
        self.window_size = window_size
        self.min_samples = min_samples
        self.windows = {}  # Store windows for different streams/classes
        self.window_labels = {}  # Store labels for each window
        self.current_window_id = 0
        
    def add_sample(self, embedding: np.ndarray, label: Optional[int] = None, 
                   window_id: str = 'default'):
        """
        Add a sample to the specified window.
        
        Args:
            embedding (np.ndarray): Single embedding vector of shape (n_features,)
            label (int, optional): Label for the sample
            window_id (str): Identifier for the window
        """
        if window_id not in self.windows:
            self.windows[window_id] = deque(maxlen=self.window_size)
            self.window_labels[window_id] = deque(maxlen=self.window_size)
        
        # Add embedding and label to respective deques
        self.windows[window_id].append(embedding.copy())
        self.window_labels[window_id].append(label)
    
    def add_batch(self, embeddings: np.ndarray, labels: Optional[np.ndarray] = None, 
                  window_id: str = 'default'):
        """
        Add a batch of samples to the specified window.
        
        Args:
            embeddings (np.ndarray): Embeddings of shape (n_samples, n_features)
            labels (np.ndarray, optional): Labels of shape (n_samples,)
            window_id (str): Identifier for the window
        """
        if labels is not None and len(embeddings) != len(labels):
            raise ValueError("Embeddings and labels must have the same length")
        
        for i, emb in enumerate(embeddings):
            label = labels[i] if labels is not None else None
            self.add_sample(emb, label, window_id)
    
    def get_window_stats(self, window_id: str = 'default') -> Optional[Dict]:
        """
        Get statistics for the specified window.
        
        Args:
            window_id (str): Identifier for the window
            
        Returns:
            Dict or None: Statistics dict with 'mean', 'covariance', etc., or None if insufficient samples
        """
        if window_id not in self.windows:
            return None
        
        embeddings_list = list(self.windows[window_id])
        
        if len(embeddings_list) < self.min_samples:
            return None
        
        embeddings = np.array(embeddings_list)
        
        # Calculate mean and covariance
        mean_vector = np.mean(embeddings, axis=0)
        cov_matrix = np.cov(embeddings.T)
        
        # Handle edge case where covariance matrix might be singular
        if cov_matrix.ndim == 1:
            cov_matrix = np.diag(cov_matrix)
        
        # Add small regularization to diagonal to ensure positive definiteness
        reg_param = 1e-6
        cov_matrix = cov_matrix + reg_param * np.eye(cov_matrix.shape[0])
        
        stats = {
            'mean': mean_vector,
            'covariance': cov_matrix,
            'n_samples': len(embeddings),
            'embedding_dim': embeddings.shape[1],
            'labels': list(self.window_labels[window_id])  # Current labels in window
        }
        
        return stats
    
    def get_per_label_stats(self, window_id: str = 'default') -> Optional[Dict[int, Dict]]:
        """
        Get statistics for each label in the window.
        
        Args:
            window_id (str): Identifier for the window
            
        Returns:
            Dict or None: Dictionary mapping labels to their statistics
        """
        if window_id not in self.windows:
            return None
        
        embeddings_list = list(self.windows[window_id])
        labels_list = list(self.window_labels[window_id])
        
        if len(embeddings_list) < self.min_samples:
            return None
        
        embeddings = np.array(embeddings_list)
        labels = np.array(labels_list)
        
        # Filter out None labels
        valid_mask = [l is not None for l in labels]
        if not any(valid_mask):
            return None
        
        valid_embeddings = embeddings[valid_mask]
        valid_labels = labels[valid_mask]
        
        unique_labels = np.unique(valid_labels)
        per_label_stats = {}
        
        for label in unique_labels:
            label_mask = valid_labels == label
            label_embeddings = valid_embeddings[label_mask]
            
            if len(label_embeddings) >= max(2, self.min_samples // 4):  # Minimum samples per class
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
        
        return per_label_stats if per_label_stats else None
    
    def reset_window(self, window_id: str = 'default'):
        """
        Reset the specified window.
        
        Args:
            window_id (str): Identifier for the window
        """
        if window_id in self.windows:
            del self.windows[window_id]
            del self.window_labels[window_id]
    
    def get_window_size(self, window_id: str = 'default') -> int:
        """
        Get the current size of the window.
        
        Args:
            window_id (str): Identifier for the window
            
        Returns:
            int: Current window size
        """
        if window_id not in self.windows:
            return 0
        return len(self.windows[window_id])
    
    def is_ready(self, window_id: str = 'default') -> bool:
        """
        Check if the window has enough samples for statistics computation.
        
        Args:
            window_id (str): Identifier for the window
            
        Returns:
            bool: True if window has enough samples
        """
        return self.get_window_size(window_id) >= self.min_samples


def simulate_stream_data(n_batches=20, batch_size=50, n_features=512, n_classes=5, 
                        drift_point=None, drift_magnitude=0.5):
    """
    Simulate streaming data with potential drift.
    
    Args:
        n_batches (int): Number of batches to generate
        batch_size (int): Size of each batch
        n_features (int): Number of features
        n_classes (int): Number of classes
        drift_point (int, optional): Batch index where drift occurs
        drift_magnitude (float): Magnitude of drift when it occurs
        
    Yields:
        tuple: (batch_embeddings, batch_labels) for each batch
    """
    np.random.seed(456)
    
    for i in range(n_batches):
        # Generate batch embeddings
        embeddings = np.random.randn(batch_size, n_features).astype(np.float32)
        
        # Add some structure
        for j in range(min(10, n_features)):
            embeddings[:, j] += 0.2 * np.random.randn(batch_size)
        
        # Generate labels
        labels = np.random.randint(0, n_classes, batch_size)
        
        # Introduce drift if specified
        if drift_point is not None and i >= drift_point:
            # Shift the distribution to simulate drift
            drift_shift = drift_magnitude * np.random.randn(1, n_features)
            embeddings += drift_shift.astype(np.float32)
        
        yield embeddings, labels


if __name__ == "__main__":
    # Example usage
    print("Creating window modeler...")
    window_modeler = WindowModeler(window_size=100, min_samples=10)
    
    # Simulate streaming data
    stream_generator = simulate_stream_data(n_batches=10, batch_size=30, 
                                          drift_point=7, drift_magnitude=0.8)
    
    batch_idx = 0
    for batch_embeddings, batch_labels in stream_generator:
        print(f"\nProcessing batch {batch_idx}")
        print(f"Batch shape: {batch_embeddings.shape}")
        
        # Add batch to window
        window_modeler.add_batch(batch_embeddings, batch_labels)
        
        # Check if window is ready and get stats
        if window_modeler.is_ready():
            stats = window_modeler.get_window_stats()
            if stats:
                print(f"Window mean norm: {np.linalg.norm(stats['mean']):.4f}")
                print(f"Window samples: {stats['n_samples']}")
            
            # Get per-label stats
            per_label_stats = window_modeler.get_per_label_stats()
            if per_label_stats:
                print(f"Labels in window: {list(per_label_stats.keys())}")
        
        batch_idx += 1