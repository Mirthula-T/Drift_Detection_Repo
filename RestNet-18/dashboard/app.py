"""
Streamlit Dashboard for DRIFTLENS
Interactive visualization for real-time concept drift detection.
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from datetime import datetime
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
import sys
import os

# Add parent directory to path to import modules
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from online_phase.drift_evaluation import generate_drift_report
from utils.frechet_distance import compute_frechet_distance


def init_session_state():
    """Initialize session state variables."""
    if 'distances' not in st.session_state:
        st.session_state.distances = []
    if 'timestamps' not in st.session_state:
        st.session_state.timestamps = []
    if 'drift_points' not in st.session_state:
        st.session_state.drift_points = []
    if 'warnings' not in st.session_state:
        st.session_state.warnings = []
    if 'threshold' not in st.session_state:
        st.session_state.threshold = 1.0
    if 'batch_count' not in st.session_state:
        st.session_state.batch_count = 0
    if 'simulation_active' not in st.session_state:
        st.session_state.simulation_active = False


def add_data_point(distance, is_drift=False, is_warning=False):
    """Add a new data point to the session state."""
    timestamp = len(st.session_state.distances)
    st.session_state.distances.append(distance)
    st.session_state.timestamps.append(timestamp)
    
    if is_drift:
        st.session_state.drift_points.append(timestamp)
    if is_warning:
        st.session_state.warnings.append(timestamp)


def reset_simulation():
    """Reset all simulation data."""
    st.session_state.distances = []
    st.session_state.timestamps = []
    st.session_state.drift_points = []
    st.session_state.warnings = []
    st.session_state.batch_count = 0
    st.session_state.simulation_active = False


def create_time_series_plot():
    """Create time series plot of distances."""
    if not st.session_state.distances:
        st.warning("No data available yet. Run the simulation to see the plot.")
        return
    
    fig = go.Figure()
    
    # Add distance line
    fig.add_trace(go.Scatter(
        x=st.session_state.timestamps,
        y=st.session_state.distances,
        mode='lines+markers',
        name='Fréchet Distance',
        line=dict(color='blue'),
        marker=dict(size=6)
    ))
    
    # Add threshold line
    fig.add_hline(y=st.session_state.threshold, 
                  line_dash="dash", 
                  line_color="red",
                  annotation_text=f"Drift Threshold ({st.session_state.threshold:.2f})",
                  annotation_position="top left")
    
    # Add warning line (80% of threshold)
    warning_level = 0.8 * st.session_state.threshold
    fig.add_hline(y=warning_level,
                  line_dash="dot",
                  line_color="orange",
                  annotation_text=f"Warning Level ({warning_level:.2f})",
                  annotation_position="bottom right")
    
    # Mark drift points
    if st.session_state.drift_points:
        drift_x = [st.session_state.timestamps[i] for i in st.session_state.drift_points]
        drift_y = [st.session_state.distances[i] for i in st.session_state.drift_points]
        fig.add_trace(go.Scatter(
            x=drift_x,
            y=drift_y,
            mode='markers',
            name='Drift Detected',
            marker=dict(color='red', size=10, symbol='x')
        ))
    
    # Mark warning points
    if st.session_state.warnings:
        warning_x = [st.session_state.timestamps[i] for i in st.session_state.warnings]
        warning_y = [st.session_state.distances[i] for i in st.session_state.warnings]
        fig.add_trace(go.Scatter(
            x=warning_x,
            y=warning_y,
            mode='markers',
            name='Warning',
            marker=dict(color='orange', size=8, symbol='diamond')
        ))
    
    fig.update_layout(
        title='Real-Time Fréchet Distance Over Time',
        xaxis_title='Time (Batch Number)',
        yaxis_title='Fréchet Distance',
        hovermode='x unified'
    )
    
    return fig


def create_distribution_comparison_plot():
    """Create comparison plot of baseline vs current distribution."""
    if len(st.session_state.distances) < 2:
        st.warning("Need more data to create distribution comparison.")
        return None
    
    # Just show the latest distance as an example
    latest_distance = st.session_state.distances[-1]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Create a simple visualization showing the latest distance
    ax.bar(['Latest Distance'], [latest_distance], color='lightblue', alpha=0.7, label='Current Distance')
    ax.axhline(y=st.session_state.threshold, color='red', linestyle='--', label=f'Threshold ({st.session_state.threshold:.2f})')
    ax.axhline(y=0.8 * st.session_state.threshold, color='orange', linestyle=':', label=f'Warning Level ({0.8 * st.session_state.threshold:.2f})')
    
    ax.set_ylabel('Fréchet Distance')
    ax.set_title('Current vs Baseline Distribution Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    return fig


def create_statistics_panel():
    """Create a panel with drift detection statistics."""
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Batches", len(st.session_state.distances))
    
    with col2:
        drift_count = len(st.session_state.drift_points)
        st.metric("Drift Events", drift_count)
    
    with col3:
        warning_count = len(st.session_state.warnings)
        st.metric("Warnings", warning_count)
    
    with col4:
        avg_distance = np.mean(st.session_state.distances) if st.session_state.distances else 0
        st.metric("Avg Distance", f"{avg_distance:.3f}")


def create_real_time_simulation():
    """Create a real-time simulation of drift detection."""
    st.subheader("Real-Time Drift Detection Simulation")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        drift_probability = st.slider("Drift Probability", 0.0, 1.0, 0.1, help="Probability of drift occurring in each batch")
        drift_magnitude = st.slider("Drift Magnitude", 0.1, 3.0, 0.8, help="Magnitude of distribution shift when drift occurs")
    
    with col2:
        threshold = st.number_input("Drift Detection Threshold", min_value=0.1, max_value=10.0, value=st.session_state.threshold, step=0.1)
        st.session_state.threshold = threshold
        
        reset_btn = st.button("Reset Simulation", on_click=reset_simulation)
    
    # Create placeholders for real-time updates
    plot_placeholder = st.empty()
    stats_placeholder = st.empty()
    status_placeholder = st.empty()
    
    # Start simulation button
    if st.button("Start Simulation"):
        st.session_state.simulation_active = True
        
        # Simulate drift detection process
        for i in range(50):  # Simulate 50 batches
            if not st.session_state.simulation_active:
                break
                
            # Simulate a distance value
            # Initially close to baseline, then occasionally drift
            base_distance = np.random.normal(0.5, 0.2)  # Normal operation around 0.5
            
            # Occasionally introduce drift
            if np.random.random() < drift_probability:
                base_distance += np.random.normal(drift_magnitude, 0.3)  # Add drift
            
            # Ensure non-negative distance
            base_distance = max(0.0, base_distance)
            
            # Determine if drift or warning
            is_drift = base_distance > threshold
            is_warning = base_distance > 0.8 * threshold and not is_drift
            
            # Add to session state
            add_data_point(base_distance, is_drift, is_warning)
            
            # Update status
            status_msg = f"Batch {len(st.session_state.distances)}: Distance = {base_distance:.3f}"
            if is_drift:
                status_msg += " 🚨 DRIFT DETECTED!"
            elif is_warning:
                status_msg += " ⚠️ WARNING!"
            
            status_placeholder.info(status_msg)
            
            # Update plots
            with plot_placeholder.container():
                st.plotly_chart(create_time_series_plot(), use_container_width=True)
            
            with stats_placeholder.container():
                create_statistics_panel()
            
            # Slow down simulation for visibility
            time.sleep(0.5)
    
    if st.button("Stop Simulation"):
        st.session_state.simulation_active = False


def create_manual_detection_tab():
    """Create a tab for manual drift detection with custom parameters."""
    st.header("Manual Drift Detection")
    
    st.write("""
    Upload or input your own data to test the drift detection system.
    You can compare two distributions by entering their mean vectors and covariance matrices.
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Baseline Distribution")
        baseline_mean_input = st.text_area("Baseline Mean Vector (comma-separated)", "0,0")
        baseline_cov_input = st.text_area("Baseline Covariance Matrix (comma-separated rows)", "1,0.5;0.5,1")
    
    with col2:
        st.subheader("Current Distribution")
        current_mean_input = st.text_area("Current Mean Vector (comma-separated)", "0.5,0.5")
        current_cov_input = st.text_area("Current Covariance Matrix (comma-separated rows)", "1.2,0.3;0.3,0.8")
    
    # Parse inputs
    try:
        baseline_mean = np.array([float(x.strip()) for x in baseline_mean_input.split(',')])
        current_mean = np.array([float(x.strip()) for x in current_mean_input.split(',')])
        
        baseline_cov_rows = baseline_cov_input.split(';')
        baseline_cov = np.array([[float(x.strip()) for x in row.split(',')] for row in baseline_cov_rows])
        
        current_cov_rows = current_cov_input.split(';')
        current_cov = np.array([[float(x.strip()) for x in row.split(',')] for row in current_cov_rows])
        
        # Compute Fréchet distance
        distance = compute_frechet_distance(baseline_mean, baseline_cov, current_mean, current_cov)
        
        st.success(f"Computed Fréchet Distance: {distance:.4f}")
        
        # Compare with threshold
        threshold = st.slider("Detection Threshold", 0.1, 5.0, 1.0)
        if distance > threshold:
            st.error(f"🚨 DRIFT DETECTED! Distance ({distance:.4f}) exceeds threshold ({threshold:.2f})")
        else:
            st.info(f"No drift detected. Distance ({distance:.4f}) is below threshold ({threshold:.2f})")
        
    except Exception as e:
        st.error(f"Error parsing inputs: {str(e)}")


def create_about_tab():
    """Create an about section for the dashboard."""
    st.header("About DRIFTLENS")
    
    st.markdown("""
    ## DRIFTLENS - Unsupervised Real-Time Concept Drift Detection System
    
    DRIFTLENS is an advanced system for detecting concept drift in streaming data using deep learning representations and Fréchet distance computation.
    
    ### Key Features:
    - **Deep Learning Embeddings**: Uses pretrained models to extract meaningful representations
    - **Unsupervised Detection**: No need for labeled data during deployment
    - **Real-Time Monitoring**: Continuous monitoring of data distributions
    - **Multiple Detection Modes**: Both global and per-class drift detection
    - **Interactive Dashboard**: Real-time visualization of drift events
    
    ### How It Works:
    1. **Offline Phase**: Establishes baseline distributions from normal data
    2. **Online Phase**: Continuously monitors streaming data against baselines
    3. **Distance Computation**: Calculates Fréchet distance between distributions
    4. **Drift Evaluation**: Compares distances to thresholds for drift detection
    5. **Visualization**: Provides real-time dashboard for monitoring
    
    ### Mathematical Foundation:
    The system uses the Fréchet distance formula:
    ```
    D² = ||μ₁ - μ₂||² + Tr(Σ₁ + Σ₂ - 2(Σ₁Σ₂)^(1/2))
    ```
    Where μ represents mean vectors and Σ represents covariance matrices.
    """)
    
    # st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/6/6e/Fr%C3%A9chet_distance_illustration.png/800px-Fr%C3%A9chet_distance_illustration.png", caption="Illustration of Fréchet Distance Concept", use_column_width=True)


def main():
    """Main function to run the Streamlit dashboard."""
    st.set_page_config(
        page_title="DRIFTLENS - Concept Drift Detection",
        page_icon="📊",
        layout="wide"
    )
    
    st.title("🔍 DRIFTLENS - Real-Time Concept Drift Detection Dashboard")
    
    # Initialize session state
    init_session_state()
    
    # Create tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Live Monitoring", "📈 Manual Detection", "⚙️ Configuration", "ℹ️ About"])
    
    with tab1:
        create_real_time_simulation()
    
    with tab2:
        create_manual_detection_tab()
    
    with tab3:
        st.header("Configuration Settings")
        
        st.subheader("Drift Detection Parameters")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            threshold = st.number_input("Drift Detection Threshold", 
                                      min_value=0.01, max_value=10.0, 
                                      value=st.session_state.threshold, 
                                      step=0.05,
                                      help="Distance threshold above which drift is detected")
            st.session_state.threshold = threshold
        
        with col2:
            warning_ratio = st.slider("Warning Level Ratio", 
                                    min_value=0.1, max_value=0.99, 
                                    value=0.8, step=0.05,
                                    help="Ratio of threshold that triggers warnings")
        
        with col3:
            consecutive_count = st.slider("Consecutive Count for Drift", 
                                        min_value=1, max_value=10, 
                                        value=3, step=1,
                                        help="Number of consecutive points above threshold to confirm drift")
        
        st.subheader("Visualization Settings")
        show_confidence = st.checkbox("Show Confidence Intervals", value=False)
        auto_refresh = st.checkbox("Auto-refresh Plots", value=True)
        
        # Display current settings
        st.subheader("Current Configuration")
        st.json({
            "drift_threshold": threshold,
            "warning_level": threshold * warning_ratio,
            "consecutive_count_for_drift": consecutive_count,
            "show_confidence": show_confidence,
            "auto_refresh": auto_refresh
        })
    
    with tab4:
        create_about_tab()
    
    # Add footer
    st.markdown("---")
    st.caption(f"DRIFTLENS Dashboard | Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()