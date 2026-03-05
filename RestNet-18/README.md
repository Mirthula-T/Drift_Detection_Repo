# DRIFTLENS - Unsupervised Real-Time Concept Drift Detection System

## Overview
DRIFTLENS is an unsupervised concept drift detection system that uses deep learning representations to detect changes in data distributions over time. The system implements Fréchet distance computation between baseline and streaming data distributions to identify concept drift in real-time.

## Features
- Deep learning-based feature extraction using pretrained models
- Baseline modeling of data distributions
- Real-time drift detection using Fréchet distance
- Per-batch and per-label drift detection
- Interactive visualization dashboard
- Threshold estimation for automatic drift detection

## Tech Stack
- Python
- PyTorch
- NumPy
- SciPy
- scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Pandas

## Project Structure
```
driftlens_project/
├── models/
│   ├── feature_extractor.py          # Deep learning feature extraction
├── offline_phase/
│   ├── baseline_modeling.py         # Baseline distribution modeling
│   └── threshold_estimation.py      # Threshold estimation for drift detection
├── online_phase/
│   ├── window_modeling.py           # Streaming window distribution modeling
│   ├── distance_computation.py      # Fréchet distance computation
│   └── drift_evaluation.py          # Drift evaluation and detection
├── dashboard/
│   └── app.py                       # Streamlit dashboard
├── utils/
│   ├── gaussian_utils.py            # Gaussian distribution utilities
│   └── frechet_distance.py          # Fréchet distance implementation
├── data/
│   ├── baseline_dataset.csv         # Sample baseline dataset
│   └── stream_dataset.csv           # Sample streaming dataset
├── main.py                          # Main execution script
└── requirements.txt                 # Dependencies
```

## Installation
1. Clone the repository
2. Install dependencies: `pip install -r requirements.txt`
3. Run the main script: `python main.py`

## Usage
The system works in two phases:
1. **Offline Phase**: Establishes baseline distributions and estimates thresholds
2. **Online Phase**: Monitors streaming data and detects concept drift

## Algorithm
The system computes the Fréchet distance between Gaussian distributions:
D² = ||μ₁ - μ₂||² + Tr(Σ₁ + Σ₂ - 2(Σ₁Σ₂)^(1/2))

Where μ represents mean vectors and Σ represents covariance matrices.

## Visualization
The Streamlit dashboard provides real-time visualization of:
- Distance over time
- Threshold line
- Drift alerts
- Class-wise drift detection