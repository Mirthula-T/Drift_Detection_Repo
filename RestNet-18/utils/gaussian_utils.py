"""
Gaussian Utilities Module
This module provides utilities for working with Gaussian distributions,
including fitting, sampling, and statistical computations.
"""

import numpy as np
from scipy.stats import multivariate_normal
from typing import Tuple, Dict, List
import warnings


def fit_multivariate_gaussian(data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fit a multivariate Gaussian distribution to the data.
    
    Args:
        data (np.ndarray): Input data of shape (n_samples, n_features)
        
    Returns:
        Tuple[np.ndarray, np.ndarray]: Mean vector and covariance matrix
    """
    if data.ndim == 1:
        data = data.reshape(-1, 1)
    
    mean = np.mean(data, axis=0)
    cov = np.cov(data.T)
    
    # Handle edge case where covariance matrix might be singular
    if cov.ndim == 1:
        cov = np.diag(cov)
    
    # Add small regularization to diagonal to ensure positive definiteness
    reg_param = 1e-6
    cov = cov + reg_param * np.eye(cov.shape[0])
    
    return mean, cov


def sample_from_gaussian(mean: np.ndarray, cov: np.ndarray, n_samples: int) -> np.ndarray:
    """
    Sample from a multivariate Gaussian distribution.
    
    Args:
        mean (np.ndarray): Mean vector
        cov (np.ndarray): Covariance matrix
        n_samples (int): Number of samples to generate
        
    Returns:
        np.ndarray: Generated samples
    """
    return np.random.multivariate_normal(mean, cov, size=n_samples)


def gaussian_log_likelihood(data: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """
    Compute log-likelihood of data under a Gaussian distribution.
    
    Args:
        data (np.ndarray): Data points of shape (n_samples, n_features)
        mean (np.ndarray): Mean vector
        cov (np.ndarray): Covariance matrix
        
    Returns:
        np.ndarray: Log-likelihood values for each data point
    """
    return multivariate_normal.logpdf(data, mean, cov)


def mahalanobis_distance(x: np.ndarray, y: np.ndarray, inv_cov: np.ndarray) -> float:
    """
    Compute Mahalanobis distance between two points with respect to a covariance matrix.
    
    Args:
        x (np.ndarray): First point
        y (np.ndarray): Second point
        inv_cov (np.ndarray): Inverse of the covariance matrix
        
    Returns:
        float: Mahalanobis distance
    """
    diff = x - y
    return np.sqrt(diff.T @ inv_cov @ diff)


def is_positive_definite(matrix: np.ndarray) -> bool:
    """
    Check if a matrix is positive definite.
    
    Args:
        matrix (np.ndarray): Matrix to check
        
    Returns:
        bool: True if matrix is positive definite
    """
    try:
        np.linalg.cholesky(matrix)
        return True
    except np.linalg.LinAlgError:
        return False


def nearest_positive_definite(matrix: np.ndarray) -> np.ndarray:
    """
    Find the nearest positive definite matrix to the given matrix.
    
    Args:
        matrix (np.ndarray): Input matrix
        
    Returns:
        np.ndarray: Nearest positive definite matrix
    """
    # Ensure matrix is symmetric
    A = (matrix + matrix.T) / 2

    # Perform eigendecomposition
    eigvals, eigvecs = np.linalg.eigh(A)
    
    # Replace negative eigenvalues with small positive values
    eigvals = np.maximum(eigvals, 1e-8)
    
    # Reconstruct matrix
    return eigvecs @ np.diag(eigvals) @ eigvecs.T


def kl_divergence_gaussians(mean1: np.ndarray, cov1: np.ndarray,
                           mean2: np.ndarray, cov2: np.ndarray) -> float:
    """
    Compute KL divergence between two Gaussian distributions.
    
    Args:
        mean1, cov1: Parameters of the first Gaussian
        mean2, cov2: Parameters of the second Gaussian
        
    Returns:
        float: KL divergence D(P1 || P2)
    """
    dim = len(mean1)
    
    # Compute inverse of cov2
    try:
        inv_cov2 = np.linalg.inv(cov2)
    except np.linalg.LinAlgError:
        # Use pseudo-inverse if matrix is singular
        inv_cov2 = np.linalg.pinv(cov2)
    
    # Compute difference of means
    mean_diff = mean2 - mean1
    
    # Compute trace term
    trace_term = np.trace(inv_cov2 @ cov1)
    
    # Compute quadratic term
    quad_term = mean_diff.T @ inv_cov2 @ mean_diff
    
    # Compute log determinant term
    try:
        det1 = np.linalg.det(cov1)
        det2 = np.linalg.det(cov2)
        if det1 <= 0 or det2 <= 0:
            log_det_term = 0.0
        else:
            log_det_term = np.log(det2 / det1)
    except np.linalg.LinAlgError:
        # If determinant computation fails, skip this term
        log_det_term = 0.0
    
    kl_div = 0.5 * (trace_term + quad_term - dim + log_det_term)
    return max(0.0, kl_div)  # Ensure non-negative


def bhattacharyya_distance_gaussians(mean1: np.ndarray, cov1: np.ndarray,
                                    mean2: np.ndarray, cov2: np.ndarray) -> float:
    """
    Compute Bhattacharyya distance between two Gaussian distributions.
    
    Args:
        mean1, cov1: Parameters of the first Gaussian
        mean2, cov2: Parameters of the second Gaussian
        
    Returns:
        float: Bhattacharyya distance
    """
    # Compute average covariance
    avg_cov = (cov1 + cov2) / 2.0
    
    try:
        inv_avg_cov = np.linalg.inv(avg_cov)
    except np.linalg.LinAlgError:
        # Use pseudo-inverse if matrix is singular
        inv_avg_cov = np.linalg.pinv(avg_cov)
    
    # Compute mean difference
    mean_diff = mean1 - mean2
    
    # Compute the three terms of Bhattacharyya distance
    term1 = 0.125 * mean_diff.T @ inv_avg_cov @ mean_diff
    term2 = 0.5 * np.log(np.linalg.det(avg_cov) / np.sqrt(np.linalg.det(cov1) * np.linalg.det(cov2)))
    
    return term1 + term2


def wasserstein_2_distance_gaussians(mean1: np.ndarray, cov1: np.ndarray,
                                    mean2: np.ndarray, cov2: np.ndarray) -> float:
    """
    Compute 2-Wasserstein distance between two Gaussian distributions.
    This is equivalent to the Fréchet distance for Gaussians.
    
    Args:
        mean1, cov1: Parameters of the first Gaussian
        mean2, cov2: Parameters of the second Gaussian
        
    Returns:
        float: 2-Wasserstein distance
    """
    # Mean difference squared
    mean_diff_sq = np.sum((mean1 - mean2)**2)
    
    # Compute square root of (cov1^{1/2} * cov2 * cov1^{1/2})^{1/2}
    try:
        # First compute cov1^{1/2}
        sqrt_cov1 = np.linalg.cholesky(cov1 + 1e-8*np.eye(cov1.shape[0]))
        # Alternative approach using eigendecomposition if Cholesky fails
        if not is_positive_definite(cov1 + 1e-8*np.eye(cov1.shape[0])):
            eigvals, eigvecs = np.linalg.eigh(cov1 + 1e-8*np.eye(cov1.shape[0]))
            eigvals = np.maximum(eigvals, 1e-8)
            sqrt_cov1 = eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T
    except np.linalg.LinAlgError:
        # Fallback: use scipy sqrtm
        from scipy.linalg import sqrtm
        sqrt_cov1 = sqrtm(cov1 + 1e-8*np.eye(cov1.shape[0])).real
    
    # Compute sqrt_cov1 @ cov2 @ sqrt_cov1
    temp_matrix = sqrt_cov1 @ cov2 @ sqrt_cov1
    
    # Compute square root of this matrix
    try:
        cross_term_matrix = np.linalg.cholesky(temp_matrix + 1e-8*np.eye(temp_matrix.shape[0]))
        if not is_positive_definite(temp_matrix + 1e-8*np.eye(temp_matrix.shape[0])):
            eigvals, eigvecs = np.linalg.eigh(temp_matrix + 1e-8*np.eye(temp_matrix.shape[0]))
            eigvals = np.maximum(eigvals, 1e-8)
            cross_term_matrix = eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T
    except np.linalg.LinAlgError:
        from scipy.linalg import sqrtm
        cross_term_matrix = sqrtm(temp_matrix + 1e-8*np.eye(temp_matrix.shape[0])).real

    # Trace of the cross-term matrix
    trace_cross = np.trace(cross_term_matrix)
    
    # Compute final Wasserstein distance
    w2_squared = mean_diff_sq + np.trace(cov1) + np.trace(cov2) - 2 * trace_cross
    w2_squared = max(0.0, w2_squared)  # Ensure non-negative
    
    return np.sqrt(w2_squared)


def generate_multimodal_gaussian_data(n_samples: int, means: List[np.ndarray], 
                                     covs: List[np.ndarray], 
                                     weights: List[float] = None) -> np.ndarray:
    """
    Generate data from a mixture of Gaussian distributions.
    
    Args:
        n_samples (int): Number of samples to generate
        means (List[np.ndarray]): List of mean vectors
        covs (List[np.ndarray]): List of covariance matrices
        weights (List[float], optional): Weights for each component
        
    Returns:
        np.ndarray: Generated samples
    """
    n_components = len(means)
    
    if weights is None:
        weights = [1.0/n_components] * n_components
    
    # Normalize weights
    weights = np.array(weights)
    weights = weights / weights.sum()
    
    # Determine samples per component
    samples_per_component = np.random.multinomial(n_samples, weights)
    
    all_samples = []
    for i, n_comp_samples in enumerate(samples_per_component):
        if n_comp_samples > 0:
            samples = sample_from_gaussian(means[i], covs[i], n_comp_samples)
            all_samples.append(samples)
    
    if all_samples:
        return np.vstack(all_samples)
    else:
        return np.empty((0, means[0].shape[0]))


def estimate_gaussian_parameters_online(data_stream, initial_mean=None, initial_cov=None,
                                       forgetting_factor=0.99):
    """
    Estimate Gaussian parameters incrementally from a data stream.
    
    Args:
        data_stream: Generator or iterable of data batches
        initial_mean: Initial mean estimate
        initial_cov: Initial covariance estimate
        forgetting_factor: How much to weight recent data (0.0 to 1.0)
        
    Yields:
        Tuple[np.ndarray, np.ndarray]: Current estimates of mean and covariance
    """
    # Initialize parameters
    if initial_mean is None:
        first_batch = next(data_stream)
        mean_estimate = np.mean(first_batch, axis=0)
        cov_estimate = np.cov(first_batch.T)
        if cov_estimate.ndim == 1:
            cov_estimate = np.diag(cov_estimate)
        n_samples = len(first_batch)
    else:
        mean_estimate = initial_mean
        cov_estimate = initial_cov
        n_samples = 1  # Start count
    
    yield mean_estimate.copy(), cov_estimate.copy()
    
    # Process remaining batches
    for batch in data_stream:
        batch_mean = np.mean(batch, axis=0)
        batch_cov = np.cov(batch.T)
        if batch_cov.ndim == 1:
            batch_cov = np.diag(batch_cov)
        
        # Update estimates with forgetting factor
        n_batch = len(batch)
        
        # Update mean
        total_weight = n_samples * forgetting_factor + n_batch
        mean_estimate = (n_samples * forgetting_factor * mean_estimate + 
                        n_batch * batch_mean) / total_weight
        
        # Update covariance (simplified approach)
        old_weight = n_samples * forgetting_factor / total_weight
        new_weight = n_batch / total_weight
        cov_estimate = old_weight * cov_estimate + new_weight * batch_cov
        
        # Update sample count
        n_samples = total_weight
        
        yield mean_estimate.copy(), cov_estimate.copy()


if __name__ == "__main__":
    # Example usage
    print("Testing Gaussian utilities...")
    
    # Generate sample data
    np.random.seed(12345)
    data = np.random.multivariate_normal([1, 2], [[1, 0.5], [0.5, 1]], size=1000)
    
    # Fit Gaussian
    mean, cov = fit_multivariate_gaussian(data)
    print(f"Fitted mean: {mean}")
    print(f"Fitted covariance:\n{cov}")
    
    # Sample from fitted Gaussian
    samples = sample_from_gaussian(mean, cov, 5)
    print(f"Sampled points:\n{samples}")
    
    # Compute log-likelihood
    ll = gaussian_log_likelihood(samples, mean, cov)
    print(f"Log-likelihoods: {ll}")
    
    # Compute distances
    mean2 = np.array([2, 3])
    cov2 = np.array([[1.5, 0.3], [0.3, 1.2]])
    
    kl_div = kl_divergence_gaussians(mean, cov, mean2, cov2)
    print(f"KL divergence: {kl_div:.4f}")
    
    bhattacharyya = bhattacharyya_distance_gaussians(mean, cov, mean2, cov2)
    print(f"Bhattacharyya distance: {bhattacharyya:.4f}")
    
    w2_dist = wasserstein_2_distance_gaussians(mean, cov, mean2, cov2)
    print(f"Wasserstein-2 distance: {w2_dist:.4f}")