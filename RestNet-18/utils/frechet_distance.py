"""
Fréchet Distance Computation Module
This module implements the Fréchet distance computation between two multivariate Gaussian distributions.
"""

import numpy as np
from scipy.linalg import sqrtm
from typing import Tuple
import warnings


def compute_frechet_distance(mu1: np.ndarray, sigma1: np.ndarray,
                            mu2: np.ndarray, sigma2: np.ndarray) -> float:
    """
    Compute the Fréchet distance between two multivariate Gaussian distributions.
    
    The Fréchet distance (also known as the Wasserstein-2 distance for Gaussians) 
    is calculated as:
    D^2 = ||μ1 - μ2||^2 + Tr(Σ1 + Σ2 - 2*(Σ1^(1/2) * Σ2 * Σ1^(1/2))^(1/2))
    
    Args:
        mu1 (np.ndarray): Mean vector of the first distribution
        sigma1 (np.ndarray): Covariance matrix of the first distribution
        mu2 (np.ndarray): Mean vector of the second distribution
        sigma2 (np.ndarray): Covariance matrix of the second distribution
        
    Returns:
        float: Fréchet distance between the two distributions
    """
    # Ensure inputs are numpy arrays
    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)
    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)
    
    # Check dimensions
    if mu1.shape != mu2.shape:
        raise ValueError(f'Mean vectors have different shapes: {mu1.shape} vs {mu2.shape}')
    
    if sigma1.shape != sigma2.shape:
        raise ValueError(f'Covariance matrices have different shapes: {sigma1.shape} vs {sigma2.shape}')
    
    if len(mu1) != sigma1.shape[0]:
        raise ValueError(f'Mean vector length {len(mu1)} does not match covariance matrix dimensions {sigma1.shape}')
    
    # Compute the squared difference of means
    diff_mu = mu1 - mu2
    mean_diff_sq = np.dot(diff_mu, diff_mu)
    
    # Compute the matrix square root of sigma1
    try:
        sqrt_sigma1 = sqrtm(sigma1)
        # Ensure the result is real (numerical errors can cause small imaginary parts)
        sqrt_sigma1 = np.real_if_close(sqrt_sigma1)
    except np.linalg.LinAlgError:
        # If matrix is singular, add small regularization
        reg_param = 1e-6
        sqrt_sigma1 = sqrtm(sigma1 + reg_param * np.eye(sigma1.shape[0]))
        sqrt_sigma1 = np.real_if_close(sqrt_sigma1)
    
    # Compute sqrt_sigma1 * sigma2 * sqrt_sigma1
    intermediate_matrix = sqrt_sigma1 @ sigma2 @ sqrt_sigma1
    
    # Compute the square root of this intermediate matrix
    try:
        sqrt_intermediate = sqrtm(intermediate_matrix)
        # Ensure the result is real
        sqrt_intermediate = np.real_if_close(sqrt_intermediate)
    except np.linalg.LinAlgError:
        # If matrix is singular, add small regularization
        reg_param = 1e-6
        sqrt_intermediate = sqrtm(intermediate_matrix + reg_param * np.eye(intermediate_matrix.shape[0]))
        sqrt_intermediate = np.real_if_close(sqrt_intermediate)
    
    # Compute the trace term: Tr(sigma1 + sigma2 - 2*sqrt_intermediate)
    trace_term = np.trace(sigma1 + sigma2 - 2.0 * sqrt_intermediate)
    
    # Final Fréchet distance
    frechet_dist_sq = mean_diff_sq + trace_term
    
    # Ensure non-negative (due to numerical errors)
    frechet_dist_sq = max(0.0, frechet_dist_sq)
    
    return np.sqrt(frechet_dist_sq)


def compute_frechet_distance_numeric_safe(mu1: np.ndarray, sigma1: np.ndarray,
                                        mu2: np.ndarray, sigma2: np.ndarray,
                                        eps: float = 1e-6) -> float:
    """
    Compute Fréchet distance with numerical stability improvements.
    
    Args:
        mu1, sigma1: Parameters of the first Gaussian
        mu2, sigma2: Parameters of the second Gaussian
        eps: Small constant for numerical stability
        
    Returns:
        float: Numerically stable Fréchet distance
    """
    # Ensure inputs are numpy arrays
    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)
    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)
    
    # Add small regularization to ensure positive definiteness
    sigma1 = sigma1 + eps * np.eye(sigma1.shape[0])
    sigma2 = sigma2 + eps * np.eye(sigma2.shape[0])
    
    # Compute the squared difference of means
    diff_mu = mu1 - mu2
    mean_diff_sq = diff_mu @ diff_mu
    
    # Compute sigma1^(1/2) using SVD for numerical stability
    try:
        u1, s1, vh1 = np.linalg.svd(sigma1)
        sqrt_sigma1 = u1 @ np.diag(np.sqrt(s1)) @ vh1
    except np.linalg.LinAlgError:
        # Fallback to sqrtm if SVD fails
        sqrt_sigma1 = sqrtm(sigma1 + eps * np.eye(sigma1.shape[0]))
        sqrt_sigma1 = np.real_if_close(sqrt_sigma1)
    
    # Compute the middle product: sqrt_sigma1 @ sigma2 @ sqrt_sigma1
    middle_matrix = sqrt_sigma1 @ sigma2 @ sqrt_sigma1
    
    # Compute (sqrt_sigma1 @ sigma2 @ sqrt_sigma1)^(1/2)
    try:
        u2, s2, vh2 = np.linalg.svd(middle_matrix)
        sqrt_middle = u2 @ np.diag(np.sqrt(s2)) @ vh2
    except np.linalg.LinAlgError:
        # Fallback to sqrtm if SVD fails
        sqrt_middle = sqrtm(middle_matrix + eps * np.eye(middle_matrix.shape[0]))
        sqrt_middle = np.real_if_close(sqrt_middle)
    
    # Compute the trace term
    trace_term = np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(sqrt_middle)
    
    # Final distance
    dist_sq = mean_diff_sq + trace_term
    dist_sq = max(0.0, dist_sq)  # Ensure non-negative
    
    return np.sqrt(dist_sq)


def compute_pairwise_frechet_distances(means: np.ndarray, covariances: np.ndarray) -> np.ndarray:
    """
    Compute pairwise Fréchet distances between multiple Gaussian distributions.
    
    Args:
        means (np.ndarray): Array of mean vectors, shape (n_distributions, n_features)
        covariances (np.ndarray): Array of covariance matrices, shape (n_distributions, n_features, n_features)
        
    Returns:
        np.ndarray: Pairwise Fréchet distances, shape (n_distributions, n_distributions)
    """
    n_dists = len(means)
    distances = np.zeros((n_dists, n_dists))
    
    for i in range(n_dists):
        for j in range(i+1, n_dists):
            dist = compute_frechet_distance(means[i], covariances[i], means[j], covariances[j])
            distances[i, j] = dist
            distances[j, i] = dist  # Matrix is symmetric
    
    return distances


def frechet_distance_with_confidence(mu1: np.ndarray, sigma1: np.ndarray,
                                    mu2: np.ndarray, sigma2: np.ndarray,
                                    n1: int, n2: int) -> Tuple[float, float]:
    """
    Compute Fréchet distance with confidence bounds based on sample sizes.
    
    Args:
        mu1, sigma1: Parameters of the first Gaussian (estimated from n1 samples)
        mu2, sigma2: Parameters of the second Gaussian (estimated from n2 samples)
        n1, n2: Sample sizes used to estimate the distributions
        
    Returns:
        Tuple[float, float]: (distance, confidence_bound)
    """
    distance = compute_frechet_distance(mu1, sigma1, mu2, sigma2)
    
    # Simple approximation of confidence bound based on sample sizes
    # This is a heuristic and not theoretically rigorous
    harmonic_mean_n = 2 / (1/n1 + 1/n2) if n1 > 0 and n2 > 0 else 1
    confidence_bound = 2.0 / np.sqrt(harmonic_mean_n)  # Approximate 95% confidence bound
    
    return distance, confidence_bound


if __name__ == "__main__":
    # Example usage
    print("Testing Fréchet distance computation...")
    
    # Create two different Gaussian distributions
    np.random.seed(42)
    
    # Distribution 1
    mu1 = np.array([0, 0])
    sigma1 = np.array([[1, 0.5], [0.5, 1]])
    
    # Distribution 2 (shifted and slightly different covariance)
    mu2 = np.array([0.5, 0.5])
    sigma2 = np.array([[1.2, 0.3], [0.3, 0.8]])
    
    # Compute Fréchet distance
    dist = compute_frechet_distance(mu1, sigma1, mu2, sigma2)
    print(f"Fréchet distance: {dist:.4f}")
    
    # Test with numerical safety
    dist_safe = compute_frechet_distance_numeric_safe(mu1, sigma1, mu2, sigma2)
    print(f"Numerically safe Fréchet distance: {dist_safe:.4f}")
    
    # Test with confidence bounds
    dist_with_conf, conf_bound = frechet_distance_with_confidence(mu1, sigma1, mu2, sigma2, 100, 100)
    print(f"Fréchet distance with confidence: {dist_with_conf:.4f} ± {conf_bound:.4f}")