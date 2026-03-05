"""
Main Execution Script for DRIFTLENS
This script orchestrates the complete concept drift detection pipeline.
"""

import numpy as np
import torch
import pandas as pd
from datetime import datetime
import os
import pickle
import argparse
from typing import Dict, Tuple, List

# Import modules
from models.feature_extractor import (
    FeatureExtractor,
    get_feature_extractor,
    get_original_resnet18,
    plot_model_architecture,
)
from offline_phase.baseline_modeling import BaselineModeler, generate_synthetic_baseline
from offline_phase.threshold_estimation import ThresholdEstimator, generate_synthetic_validation
from online_phase.window_modeling import WindowModeler, simulate_stream_data
from online_phase.distance_computation import DistanceComputer
from online_phase.drift_evaluation import DriftEvaluator
from utils.frechet_distance import compute_frechet_distance
from utils.gaussian_utils import fit_multivariate_gaussian


def plot_drift_detection_results(distance_history, thresholds, save_dir='outputs'):
    """
    Plot drift detection results as a graph and save to file.

    Args:
        distance_history: List of (batch_idx, distance, is_drift, is_warning)
        thresholds: Dict with 'batch' (and optionally 'warning' as ratio or value)
        save_dir: Directory to save the graph (default 'outputs').

    Returns:
        str: Path to the saved figure.
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    if not distance_history:
        return None

    batch_threshold = thresholds['batch']
    warning_ratio = thresholds.get('warning_ratio', 0.7)
    warning_level = warning_ratio * batch_threshold

    batches = [h[0] for h in distance_history]
    distances = [h[1] for h in distance_history]
    is_drift = [h[2] for h in distance_history]
    is_warning = [h[3] for h in distance_history]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(batches, distances, 'b-o', markersize=5, label='Fréchet distance', linewidth=1.5)
    ax.axhline(y=batch_threshold, color='red', linestyle='--', linewidth=2, label=f'Drift threshold ({batch_threshold:.3f})')
    ax.axhline(y=warning_level, color='orange', linestyle=':', linewidth=1.5, label=f'Warning level ({warning_level:.3f})')

    drift_batches = [batches[i] for i in range(len(batches)) if is_drift[i]]
    drift_distances = [distances[i] for i in range(len(distances)) if is_drift[i]]
    if drift_batches:
        ax.scatter(drift_batches, drift_distances, color='red', s=80, marker='X', zorder=5, label='Drift detected')

    warning_batches = [batches[i] for i in range(len(batches)) if is_warning[i] and not is_drift[i]]
    warning_distances = [distances[i] for i in range(len(distances)) if is_warning[i] and not is_drift[i]]
    if warning_batches:
        ax.scatter(warning_batches, warning_distances, color='orange', s=60, marker='s', zorder=5, label='Warning')

    ax.set_xlabel('Batch index', fontsize=12)
    ax.set_ylabel('Fréchet distance', fontsize=12)
    ax.set_title('Drift detection: Fréchet distance over time', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, 'drift_detection_graph.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Drift detection graph saved to {save_path}")

    # Also save interactive HTML graph (Plotly)
    try:
        import plotly.graph_objects as go
        fig_plotly = go.Figure()
        fig_plotly.add_trace(go.Scatter(x=batches, y=distances, mode='lines+markers', name='Fréchet distance', line=dict(color='blue')))
        fig_plotly.add_hline(y=batch_threshold, line_dash='dash', line_color='red', annotation_text=f'Drift threshold ({batch_threshold:.3f})')
        fig_plotly.add_hline(y=warning_level, line_dash='dot', line_color='orange', annotation_text=f'Warning ({warning_level:.3f})')
        if drift_batches:
            fig_plotly.add_trace(go.Scatter(x=drift_batches, y=drift_distances, mode='markers', name='Drift detected', marker=dict(symbol='x', size=12, color='red')))
        if warning_batches:
            fig_plotly.add_trace(go.Scatter(x=warning_batches, y=warning_distances, mode='markers', name='Warning', marker=dict(symbol='diamond', size=10, color='orange')))
        fig_plotly.update_layout(title='Drift Detection: Fréchet Distance Over Time', xaxis_title='Batch index', yaxis_title='Fréchet distance', hovermode='x unified')
        html_path = os.path.join(save_dir, 'drift_detection_graph.html')
        fig_plotly.write_html(html_path)
        print(f"Interactive drift graph saved to {html_path}")
    except Exception as e:
        print(f"Could not save HTML graph: {e}")

    return save_path


class DriftLensSystem:
    """
    Complete DRIFTLENS system that orchestrates all components.
    """
    
    def __init__(self, feature_extractor_type='resnet', window_size=100, 
                 drift_consecutive_count=3, warning_ratio=0.7):
        """
        Initialize the DRIFTLENS system.
        
        Args:
            feature_extractor_type (str): Type of feature extractor ('resnet' or 'simple_cnn')
            window_size (int): Size of the sliding window
            drift_consecutive_count (int): Consecutive points for drift detection
            warning_ratio (float): Ratio for warning level
        """
        self.feature_extractor_type = feature_extractor_type
        self.window_size = window_size
        self.drift_consecutive_count = drift_consecutive_count
        self.warning_ratio = warning_ratio
        
        # Initialize components
        self.feature_extractor = None
        self.baseline_modeler = BaselineModeler()
        self.threshold_estimator = None
        self.window_modeler = WindowModeler(window_size=window_size)
        self.distance_computer = DistanceComputer()
        self.drift_evaluator = None
        
        # Storage for system state
        self.baseline_stats = None
        self.thresholds = None
        
    def initialize_feature_extractor(self, pretrained=True):
        """
        Initialize the feature extractor.
        
        Args:
            pretrained (bool): Whether to use pretrained weights
        """
        self.feature_extractor = get_feature_extractor(
            self.feature_extractor_type, 
            pretrained=pretrained
        )
        
        # Move to GPU if available
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.feature_extractor.to(device)
        print(f"Feature extractor initialized on {device}")
    
    def offline_phase(self, baseline_data, validation_data, baseline_labels=None, 
                     validation_labels=None):
        """
        Execute the offline phase: baseline modeling and threshold estimation.
        
        Args:
            baseline_data: Training data for baseline
            validation_data: Validation data for threshold estimation
            baseline_labels: Labels for baseline data (optional)
            validation_labels: Labels for validation data (optional)
        """
        print("Starting OFFLINE PHASE...")
        print("-" * 50)
        
        # Initialize feature extractor if not already done
        if self.feature_extractor is None:
            self.initialize_feature_extractor()
        
        # Extract features from baseline data
        print("Extracting features from baseline data...")
        if isinstance(baseline_data, np.ndarray):
            baseline_embeddings = baseline_data
        else:
            # Assume it's raw data that needs feature extraction
            baseline_embeddings = self._extract_features(baseline_data)
        
        print(f"Baseline embeddings shape: {baseline_embeddings.shape}")
        
        # Fit baseline models
        print("Fitting baseline models...")
        self.baseline_modeler.fit(baseline_embeddings, baseline_labels)
        self.baseline_stats = self.baseline_modeler.get_baseline_stats()
        
        print(f"Baseline stats computed for {len(self.baseline_stats)} models")
        
        # Extract features from validation data
        print("Extracting features from validation data...")
        if isinstance(validation_data, np.ndarray):
            validation_embeddings = validation_data
        else:
            validation_embeddings = self._extract_features(validation_data)
        
        print(f"Validation embeddings shape: {validation_embeddings.shape}")
        
        # Estimate thresholds
        print("Estimating thresholds...")
        self.threshold_estimator = ThresholdEstimator(k_factor=2.0)
        self.threshold_estimator.fit(
            self.baseline_stats, 
            validation_embeddings, 
            validation_labels
        )
        self.thresholds = self.threshold_estimator.get_thresholds()
        
        print(f"Batch threshold: {self.thresholds['batch']:.4f}")
        if 'per_label' in self.thresholds:
            print(f"Per-label thresholds computed for {len(self.thresholds['per_label'])} classes")
        
        print("OFFLINE PHASE completed successfully!")
        print("-" * 50)
    
    def online_phase(self, stream_data_generator, labels_generator=None):
        """
        Execute the online phase: real-time drift detection.
        
        Args:
            stream_data_generator: Generator that yields batches of streaming data
            labels_generator: Generator that yields corresponding labels (optional)
        """
        print("Starting ONLINE PHASE...")
        print("-" * 50)
        
        # Initialize drift evaluator
        self.drift_evaluator = DriftEvaluator(
            batch_threshold=self.thresholds['batch'],
            per_label_thresholds=self.thresholds.get('per_label', {}),
            drift_consecutive_count=self.drift_consecutive_count,
            warning_ratio=self.warning_ratio
        )
        
        # Process streaming data
        batch_idx = 0
        drift_events = []
        warning_events = []
        distance_history = []  # (batch_index, distance, is_drift, is_warning)

        print("Processing streaming data...")
        
        for i, stream_batch in enumerate(stream_data_generator):
            # Get corresponding labels if available
            labels_batch = None
            if labels_generator is not None:
                try:
                    labels_batch = next(labels_generator)
                except StopIteration:
                    print("Warning: Labels generator exhausted")
                    labels_batch = None
            
            # Extract features from the batch
            if isinstance(stream_batch, np.ndarray):
                batch_embeddings = stream_batch
            else:
                batch_embeddings = self._extract_features(stream_batch)
            
            print(f"Processing batch {i+1}, shape: {batch_embeddings.shape}")
            
            # Add batch to window modeler
            self.window_modeler.add_batch(batch_embeddings, labels_batch)
            
            # Check if window is ready for analysis
            if self.window_modeler.is_ready():
                # Get window statistics
                window_stats = self.window_modeler.get_window_stats()
                
                if window_stats is not None:
                    # Compute batch distance
                    baseline_mean = self.baseline_stats['batch']['mean']
                    baseline_cov = self.baseline_stats['batch']['covariance']
                    
                    batch_distance = self.distance_computer.compute_batch_distance(
                        baseline_mean, baseline_cov,
                        window_stats['mean'], window_stats['covariance']
                    )
                    
                    # Evaluate drift
                    batch_evaluation = self.drift_evaluator.evaluate_batch_drift(
                        batch_distance, batch_index=batch_idx
                    )
                    
                    # Check for per-label statistics if labels available
                    per_label_results = {}
                    if labels_batch is not None:
                        window_per_label_stats = self.window_modeler.get_per_label_stats()
                        if window_per_label_stats:
                            per_label_results = self.distance_computer.compute_per_label_distances(
                                self.baseline_stats['per_label'],
                                window_per_label_stats
                            )
                            
                            # Evaluate per-label drift
                            label_evaluation = self.drift_evaluator.evaluate_per_label_drift(
                                per_label_results
                            )
                    
                    # Combine evaluations
                    combined_result = self.drift_evaluator.evaluate_combined_drift(
                        batch_evaluation, per_label_results
                    )
                    
                    # Record for graph output
                    distance_history.append((
                        batch_idx,
                        batch_distance,
                        combined_result['has_batch_drift'],
                        combined_result['has_warning'],
                    ))

                    # Print status with explicit distance bands and thresholds
                    drift_threshold = batch_evaluation['threshold']
                    warning_threshold = self.drift_evaluator.warning_level
                    status = (
                        f"Batch {batch_idx}: Distance={batch_distance:.4f} "
                        f"(drift_threshold={drift_threshold:.4f}, "
                        f"warning_threshold={warning_threshold:.4f})"
                    )

                    # Primary per-batch classification based on distance vs thresholds
                    if warning_threshold is None or warning_threshold <= 0:
                        # No warning threshold configured
                        if batch_distance > drift_threshold:
                            status += " [DRIFT]"
                        else:
                            status += " [NORMAL]"
                    else:
                        if batch_distance > drift_threshold:
                            status += " [DRIFT]"
                        elif batch_distance > warning_threshold:
                            status += " [WARNING]"
                        else:
                            status += " [NORMAL]"

                    # Track events based on evaluator's consecutive logic
                    if combined_result['has_batch_drift']:
                        status += " (consecutive drift detected)"
                        drift_events.append(batch_idx)
                    if combined_result['has_warning']:
                        status += " (consecutive warning detected)"
                        warning_events.append(batch_idx)

                    print(status)
                    
                    # Increment batch index
                    batch_idx += 1
                else:
                    print(f"Window not ready for analysis yet (only {self.window_modeler.get_window_size()} samples)")
            else:
                print(f"Window not ready yet ({self.window_modeler.get_window_size()}/{self.window_modeler.min_samples} samples)")
        
        print(f"\nONLINE PHASE completed!")
        print(f"Total batches processed: {batch_idx}")
        print(f"Drift events detected: {len(drift_events)} at batches {drift_events}")
        print(f"Warning events: {len(warning_events)} at batches {warning_events}")
        print("-" * 50)

        return drift_events, warning_events, distance_history
    
    def _extract_features(self, data):
        """
        Extract features from raw data using the feature extractor.
        
        Args:
            data: Raw input data
            
        Returns:
            np.ndarray: Extracted features/embeddings
        """
        # This is a simplified version - in practice, you'd need proper data preprocessing
        if isinstance(data, torch.Tensor):
            input_tensor = data
        else:
            # Convert numpy array to tensor with proper shape
            # Assuming data is (batch_size, channels, height, width) or (batch_size, features)
            if len(data.shape) == 2:  # Tabular data, convert to image-like format
                # For tabular data, we can reshape or use a different approach
                # For now, we'll treat it as flattened image data
                sqrt_size = int(np.sqrt(data.shape[1]))
                if sqrt_size * sqrt_size == data.shape[1]:
                    # Can reshape to square image
                    batch_size = data.shape[0]
                    reshaped_data = data.reshape(batch_size, 1, sqrt_size, sqrt_size)
                    input_tensor = torch.FloatTensor(reshaped_data)
                else:
                    # Cannot reshape to square, use as is with channel dimension
                    input_tensor = torch.FloatTensor(data).unsqueeze(1).unsqueeze(-1)
            else:
                input_tensor = torch.FloatTensor(data)
        
        # Ensure 4D tensor (batch, channels, height, width) for CNN
        if len(input_tensor.shape) == 2:
            input_tensor = input_tensor.unsqueeze(-1).unsqueeze(-1)  # Add H, W dims
        elif len(input_tensor.shape) == 3:
            input_tensor = input_tensor.unsqueeze(1)  # Add channel dim
        
        device = next(self.feature_extractor.parameters()).device
        input_tensor = input_tensor.to(device)
        
        # Extract features
        with torch.no_grad():
            self.feature_extractor.eval()
            features = self.feature_extractor(input_tensor)
        
        return features.cpu().numpy()
    
    def save_system_state(self, filepath):
        """
        Save the trained system state to disk.
        
        Args:
            filepath (str): Path to save the system state
        """
        state = {
            'baseline_stats': self.baseline_stats,
            'thresholds': self.thresholds,
            'config': {
                'feature_extractor_type': self.feature_extractor_type,
                'window_size': self.window_size,
                'drift_consecutive_count': self.drift_consecutive_count,
                'warning_ratio': self.warning_ratio
            }
        }
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(state, f)
        
        print(f"System state saved to {filepath}")
    
    def load_system_state(self, filepath):
        """
        Load a trained system state from disk.
        
        Args:
            filepath (str): Path to load the system state from
        """
        with open(filepath, 'rb') as f:
            state = pickle.load(f)
        
        self.baseline_stats = state['baseline_stats']
        self.thresholds = state['thresholds']
        
        # Restore config
        config = state['config']
        self.feature_extractor_type = config['feature_extractor_type']
        self.window_size = config['window_size']
        self.drift_consecutive_count = config['drift_consecutive_count']
        self.warning_ratio = config['warning_ratio']
        
        print(f"System state loaded from {filepath}")
    
    def get_summary_report(self):
        """
        Generate a summary report of the system's performance.
        
        Returns:
            str: Summary report
        """
        if self.drift_evaluator is None:
            return "System has not processed any streaming data yet."
        
        summary = self.drift_evaluator.get_summary_statistics()
        
        report = f"""
DRIFTLENS SYSTEM SUMMARY REPORT
==============================

CONFIGURATION:
- Feature extractor: {self.feature_extractor_type}
- Window size: {self.window_size}
- Drift consecutive count: {self.drift_consecutive_count}
- Warning ratio: {self.warning_ratio}

OFFLINE PHASE RESULTS:
- Baseline computed from {self.baseline_stats['batch']['n_samples']} samples
- Batch threshold: {self.thresholds['batch']:.4f}
- Labels with thresholds: {len(self.thresholds.get('per_label', {}))}

ONLINE PHASE RESULTS:
- Total batches processed: {summary['total_batches']}
- Drift events detected: {summary['drift_events']}
- Warning events: {summary['warning_events']}
- Average distance: {summary['avg_distance']:.4f}
- Maximum distance: {summary['max_distance']:.4f}
- Minimum distance: {summary['min_distance']:.4f}

PERFORMANCE METRICS:
- Drift detection rate: {summary['drift_events']/summary['total_batches']*100:.2f}% if data processed
        """
        
        return report


def generate_synthetic_data(n_samples=1000, n_features=512, n_classes=5, 
                           drift_point=None, drift_magnitude=0.5):
    """
    Generate synthetic data for testing the system.
    
    Args:
        n_samples (int): Number of samples
        n_features (int): Number of features
        n_classes (int): Number of classes
        drift_point (int, optional): Point where drift occurs
        drift_magnitude (float): Magnitude of drift
        
    Returns:
        tuple: (data, labels)
    """
    np.random.seed(42)
    
    # Generate baseline data
    data = np.random.randn(n_samples, n_features).astype(np.float32)
    
    # Add some structure
    for i in range(min(10, n_features)):
        data[:, i] += 0.3 * np.random.randn(n_samples)
    
    # Generate labels
    labels = np.random.randint(0, n_classes, n_samples)
    
    # Introduce drift if specified
    if drift_point is not None and drift_point < n_samples:
        drift_indices = slice(drift_point, n_samples)
        drift_shift = drift_magnitude * np.random.randn(1, n_features)
        data[drift_indices] += drift_shift.astype(np.float32)
    
    return data, labels


def main():
    """
    Main function to demonstrate the complete DRIFTLENS pipeline.
    """
    print("=" * 60)
    print("DRIFTLENS - Unsupervised Real-Time Concept Drift Detection System")
    print("=" * 60)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='DRIFTLENS: Concept Drift Detection System')
    parser.add_argument('--window-size', type=int, default=50, help='Sliding window size')
    parser.add_argument('--drift-consecutive', type=int, default=3, help='Consecutive points for drift detection')
    parser.add_argument('--synthetic', action='store_true', help='Use synthetic data')
    parser.add_argument('--save-model', type=str, help='Path to save trained model state')
    parser.add_argument('--load-model', type=str, help='Path to load model state')
    parser.add_argument('--drift-point', type=int, default=700, help='Point where drift occurs in synthetic data')
    parser.add_argument('--drift-magnitude', type=float, default=0.8, help='Magnitude of drift in synthetic data')
    
    args = parser.parse_args()
    
    # Create system instance
    system = DriftLensSystem(
        window_size=args.window_size,
        drift_consecutive_count=args.drift_consecutive
    )
    
    # Load model if specified
    if args.load_model:
        print(f"Loading model from {args.load_model}")
        system.load_system_state(args.load_model)
        
        # If model is loaded, we can proceed directly to online phase
        print("Model loaded. Proceeding to online phase with synthetic data...")
        
        # Generate synthetic streaming data (1000 samples total: stream only when loading)
        stream_data, stream_labels = generate_synthetic_data(
            n_samples=200,
            n_features=512,
            n_classes=5,
            drift_point=100,
            drift_magnitude=args.drift_magnitude
        )
        
        # Create generators for streaming
        def stream_generator():
            batch_size = 20
            for i in range(0, len(stream_data), batch_size):
                yield stream_data[i:i+batch_size]
        
        def labels_generator():
            batch_size = 20
            for i in range(0, len(stream_labels), batch_size):
                yield stream_labels[i:i+batch_size]
        
        # Run online phase
        drift_events, warning_events, distance_history = system.online_phase(
            stream_generator(),
            labels_generator()
        )
        if distance_history:
            plot_drift_detection_results(
                distance_history,
                {'batch': system.thresholds['batch'], 'warning_ratio': system.warning_ratio},
                save_dir='outputs',
            )
        os.makedirs('outputs', exist_ok=True)
        plot_model_architecture(save_path=os.path.join('outputs', 'model_architecture_original.png'), model_type='original')
        plot_model_architecture(save_path=os.path.join('outputs', 'model_architecture_feature_extractor.png'), model_type='feature_extractor')

    else:
        # Generate synthetic data for offline phase (1000 samples total: 600 baseline + 200 validation + 200 stream)
        print("Generating training data for offline phase...")
        baseline_data, baseline_labels = generate_synthetic_data(
            n_samples=600,
            n_features=512,
            n_classes=5
        )
        
        validation_data, validation_labels = generate_synthetic_data(
            n_samples=200,
            n_features=512,
            n_classes=5
        )
        
        # Run offline phase
        system.offline_phase(
            baseline_data=baseline_data,
            validation_data=validation_data,
            baseline_labels=baseline_labels,
            validation_labels=validation_labels
        )
        
        # Generate synthetic streaming data for online phase
        print("\nGenerating training data for online phase...")
        stream_data, stream_labels = generate_synthetic_data(
            n_samples=200,
            n_features=512,
            n_classes=5,
            drift_point=100,
            drift_magnitude=args.drift_magnitude
        )
        
        # Create generators for streaming
        def stream_generator():
            batch_size = 20
            for i in range(0, len(stream_data), batch_size):
                yield stream_data[i:i+batch_size]
        
        def labels_generator():
            batch_size = 20
            for i in range(0, len(stream_labels), batch_size):
                yield stream_labels[i:i+batch_size]
        
        # Run online phase
        drift_events, warning_events, distance_history = system.online_phase(
            stream_generator(), 
            labels_generator()
        )
        if distance_history:
            plot_drift_detection_results(
                distance_history,
                {'batch': system.thresholds['batch'], 'warning_ratio': system.warning_ratio},
                save_dir='outputs',
            )
        # Save model architecture graphs (original + feature extractor)
        os.makedirs('outputs', exist_ok=True)
        plot_model_architecture(save_path=os.path.join('outputs', 'model_architecture_original.png'), model_type='original')
        plot_model_architecture(save_path=os.path.join('outputs', 'model_architecture_feature_extractor.png'), model_type='feature_extractor')
        
        # Save model if specified
        if args.save_model:
            system.save_system_state(args.save_model)
    
    # Print summary report
    print(system.get_summary_report())
    
    print(f"\nCompleted at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)


if __name__ == "__main__":
    main()