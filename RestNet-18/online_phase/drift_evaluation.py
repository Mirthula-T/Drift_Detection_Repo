"""
Drift Evaluation Module
This module evaluates whether concept drift has occurred based on computed distances.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import pandas as pd


class DriftEvaluator:
    """
    Drift evaluator that determines if concept drift has occurred.
    """
    
    def __init__(self, batch_threshold: float, per_label_thresholds: Dict[int, float] = None,
                 drift_consecutive_count: int = 3, warning_consecutive_count: int = 2,
                 warning_ratio: float = 0.7):
        """
        Initialize the drift evaluator.
        
        Args:
            batch_threshold (float): Threshold for batch-level drift detection
            per_label_thresholds (Dict): Thresholds for per-label drift detection
            drift_consecutive_count (int): (Kept for stats) consecutive points above threshold
            warning_consecutive_count (int): (Kept for stats) consecutive points above warning level
            warning_ratio (float): Ratio of threshold for warning level (0.0 to 1.0).
                                   If <= 0 or None, no warning level is used.
        """
        self.batch_threshold = batch_threshold
        self.per_label_thresholds = per_label_thresholds or {}
        self.drift_consecutive_count = drift_consecutive_count
        self.warning_consecutive_count = warning_consecutive_count
        # Configure warning level (optional)
        if warning_ratio is None or warning_ratio <= 0:
            self.warning_level = None
        else:
            self.warning_level = warning_ratio * batch_threshold
        
        # State tracking
        self.reset_state()
    
    def reset_state(self):
        """Reset the internal state of the evaluator."""
        self.distance_history = []
        self.drift_history = []
        self.warning_history = []
        self.consecutive_above_thresh = 0
        self.consecutive_warning = 0
        self.last_drift_detected = -1
    
    def evaluate_batch_drift(self, distance: float, batch_index: int = None) -> Dict:
        """
        Evaluate if batch-level drift has occurred.
        
        Args:
            distance (float): Computed Fréchet distance
            batch_index (int, optional): Index of the current batch
            
        Returns:
            Dict: Drift evaluation results
        """
        drift_threshold = self.batch_threshold
        warning_threshold = self.warning_level

        # Primary classification per paper and user spec:
        # If FDD(b,w) > T  => DRIFT
        # If FDD(b,w) <= T => NO DRIFT (optionally split into WARNING/NORMAL).
        if warning_threshold is None:
            # No warning level configured
            is_drift = distance > drift_threshold
            is_warning_status = False
        else:
            if distance > drift_threshold:
                is_drift = True
                is_warning_status = False
            elif distance > warning_threshold:
                is_drift = False
                is_warning_status = True
            else:
                is_drift = False
                is_warning_status = False

        # Update consecutive stats (not used to gate DRIFT/WARNING decisions)
        if distance > drift_threshold:
            self.consecutive_above_thresh += 1
        else:
            self.consecutive_above_thresh = 0

        if warning_threshold is not None and distance > warning_threshold:
            self.consecutive_warning += 1
        else:
            self.consecutive_warning = 0
        
        result = {
            'batch_index': batch_index,
            'distance': distance,
            'threshold': self.batch_threshold,
            'is_drift': is_drift,
            'is_warning': is_warning_status,
            'consecutive_above_threshold': self.consecutive_above_thresh,
            'consecutive_warning': self.consecutive_warning
        }
        
        self.distance_history.append(result)
        
        if is_drift:
            self.last_drift_detected = len(self.distance_history) - 1
        
        return result
    
    def evaluate_per_label_drift(self, per_label_distances: Dict[int, float]) -> Dict:
        """
        Evaluate if per-label drift has occurred.
        
        Args:
            per_label_distances (Dict): Dictionary mapping labels to distances
            
        Returns:
            Dict: Per-label drift evaluation results
        """
        if not self.per_label_thresholds:
            return {}
        
        label_results = {}
        
        for label, distance in per_label_distances.items():
            if label in self.per_label_thresholds:
                threshold = self.per_label_thresholds[label]
                is_drift = distance > threshold
                
                label_results[label] = {
                    'distance': distance,
                    'threshold': threshold,
                    'is_drift': is_drift
                }
        
        return label_results
    
    def evaluate_combined_drift(self, distance_result: Dict, 
                               per_label_results: Dict[int, Dict] = None) -> Dict:
        """
        Combine batch and per-label drift evaluations.
        
        Args:
            distance_result (Dict): Result from batch evaluation
            per_label_results (Dict, optional): Results from per-label evaluation
            
        Returns:
            Dict: Combined drift evaluation results
        """
        combined_result = {
            'timestamp': len(self.distance_history),
            'batch_evaluation': distance_result,
            'has_batch_drift': distance_result['is_drift'],
            'has_warning': distance_result['is_warning']
        }
        
        if per_label_results:
            combined_result['per_label_evaluation'] = per_label_results
            # Check if per_label_results contains the expected structure
            if per_label_results and isinstance(per_label_results, dict):
                drift_flags = []
                for label, result in per_label_results.items():
                    if isinstance(result, dict) and 'is_drift' in result:
                        drift_flags.append(result['is_drift'])
                combined_result['has_label_drift'] = any(drift_flags) if drift_flags else False
            else:
                combined_result['has_label_drift'] = False
        else:
            combined_result['has_label_drift'] = False
            combined_result['per_label_evaluation'] = {}
        
        return combined_result
    
    def get_summary_statistics(self) -> Dict:
        """
        Get summary statistics of drift detection.
        
        Returns:
            Dict: Summary statistics
        """
        if not self.distance_history:
            return {
                'total_batches': 0,
                'drift_events': 0,
                'warning_events': 0,
                'avg_distance': 0.0,
                'max_distance': 0.0
            }
        
        distances = [item['distance'] for item in self.distance_history]
        drift_events = sum(1 for item in self.distance_history if item['is_drift'])
        warning_events = sum(1 for item in self.distance_history if item['is_warning'])
        
        return {
            'total_batches': len(self.distance_history),
            'drift_events': drift_events,
            'warning_events': warning_events,
            'avg_distance': np.mean(distances),
            'max_distance': np.max(distances),
            'min_distance': np.min(distances),
            'std_distance': np.std(distances)
        }
    
    def save_results_to_csv(self, filepath: str):
        """
        Save drift detection results to CSV.
        
        Args:
            filepath (str): Path to save the results
        """
        if not self.distance_history:
            print("No history to save.")
            return
        
        df_records = []
        for i, record in enumerate(self.distance_history):
            df_record = {
                'batch_index': record.get('batch_index', i),
                'distance': record['distance'],
                'threshold': record['threshold'],
                'is_drift': record['is_drift'],
                'is_warning': record['is_warning'],
                'consecutive_above_threshold': record['consecutive_above_threshold'],
                'consecutive_warning': record['consecutive_warning']
            }
            df_records.append(df_record)
        
        df = pd.DataFrame(df_records)
        df.to_csv(filepath, index=False)
        print(f"Results saved to {filepath}")


def analyze_drift_patterns(drift_history: List[Dict]) -> Dict:
    """
    Analyze patterns in drift detection history.
    
    Args:
        drift_history (List[Dict]): History of drift evaluations
        
    Returns:
        Dict: Analysis of drift patterns
    """
    if not drift_history:
        return {}
    
    drift_timestamps = [
        i for i, record in enumerate(drift_history) 
        if record.get('batch_evaluation', {}).get('is_drift', False)
    ]
    
    warning_timestamps = [
        i for i, record in enumerate(drift_history) 
        if record.get('batch_evaluation', {}).get('is_warning', False)
    ]
    
    distances = [record.get('batch_evaluation', {}).get('distance', 0) for record in drift_history]
    
    analysis = {
        'total_batches': len(drift_history),
        'drift_count': len(drift_timestamps),
        'warning_count': len(warning_timestamps),
        'drift_rate': len(drift_timestamps) / len(drift_history) if drift_history else 0,
        'warning_rate': len(warning_timestamps) / len(drift_history) if drift_history else 0,
        'drift_timestamps': drift_timestamps,
        'warning_timestamps': warning_timestamps,
        'distance_stats': {
            'mean': np.mean(distances) if distances else 0,
            'std': np.std(distances) if distances else 0,
            'min': np.min(distances) if distances else 0,
            'max': np.max(distances) if distances else 0
        }
    }
    
    # Calculate inter-drift intervals if there are drift events
    if len(drift_timestamps) > 1:
        intervals = np.diff(drift_timestamps)
        analysis['inter_drift_intervals'] = {
            'mean': np.mean(intervals),
            'std': np.std(intervals),
            'min': np.min(intervals),
            'max': np.max(intervals),
            'median': np.median(intervals)
        }
    
    return analysis


def generate_drift_report(evaluator: DriftEvaluator) -> str:
    """
    Generate a textual report of drift detection results.
    
    Args:
        evaluator (DriftEvaluator): Drift evaluator instance
        
    Returns:
        str: Drift detection report
    """
    summary = evaluator.get_summary_statistics()
    analysis = analyze_drift_patterns(evaluator.distance_history)
    
    report = f"""
DRIFT DETECTION REPORT
=====================

SUMMARY STATISTICS:
- Total batches processed: {summary['total_batches']}
- Drift events detected: {summary['drift_events']}
- Warning events: {summary['warning_events']}
- Average distance: {summary['avg_distance']:.4f}
- Maximum distance: {summary['max_distance']:.4f}
- Minimum distance: {summary['min_distance']:.4f}
- Distance std dev: {summary['std_distance']:.4f}

DRIFT ANALYSIS:
- Drift rate: {analysis['drift_rate']:.2%}
- Warning rate: {analysis['warning_rate']:.2%}
- Drift timestamps: {analysis['drift_timestamps']}
- Warning timestamps: {analysis['warning_timestamps']}

DISTANCE DISTRIBUTION:
- Mean: {analysis['distance_stats']['mean']:.4f}
- Std: {analysis['distance_stats']['std']:.4f}
- Min: {analysis['distance_stats']['min']:.4f}
- Max: {analysis['distance_stats']['max']:.4f}
"""
    
    if 'inter_drift_intervals' in analysis:
        intervals = analysis['inter_drift_intervals']
        report += f"""
INTER-DRIFT INTERVALS:
- Mean interval: {intervals['mean']:.2f} batches
- Std interval: {intervals['std']:.2f} batches
- Min interval: {intervals['min']} batches
- Max interval: {intervals['max']} batches
- Median interval: {intervals['median']:.2f} batches
"""
    
    return report


if __name__ == "__main__":
    # Example usage
    print("Testing drift evaluation...")
    
    # Create drift evaluator
    evaluator = DriftEvaluator(
        batch_threshold=1.5,
        drift_consecutive_count=2,
        warning_consecutive_count=2,
        warning_ratio=0.8
    )
    
    # Simulate distance values over time (some above threshold to trigger drift)
    mock_distances = [0.5, 0.7, 0.8, 1.0, 1.2, 1.8, 1.9, 2.0, 1.1, 1.2, 1.6, 1.7, 1.8, 0.9]
    
    for i, dist in enumerate(mock_distances):
        result = evaluator.evaluate_batch_drift(dist, batch_index=i)
        print(f"Batch {i}: distance={dist:.3f}, drift={result['is_drift']}, "
              f"warning={result['is_warning']}, consec_above={result['consecutive_above_threshold']}")
    
    # Get summary
    summary = evaluator.get_summary_statistics()
    print(f"\nSummary: {summary}")
    
    # Generate report
    report = generate_drift_report(evaluator)
    print(report)