"""
Deep Learning Feature Extractor Module
This module implements a feature extractor using a pretrained ResNet18 model
to extract deep learning representations from input data.
Also provides the original (full) ResNet18 model and architecture visualization.
"""

import torch
import torch.nn as nn
import torchvision.models as models
import numpy as np

# Optional: support both legacy pretrained=True and new weights API
try:
    from torchvision.models import ResNet18_Weights
    _HAS_WEIGHTS_API = True
except ImportError:
    _HAS_WEIGHTS_API = False


class FeatureExtractor(nn.Module):
    """
    Feature extractor using a pretrained ResNet18 model.
    Removes the final classification layer to return embeddings.
    """
    
    def __init__(self, pretrained=True, embedding_dim=512):
        """
        Initialize the feature extractor.
        
        Args:
            pretrained (bool): Whether to use pretrained weights
            embedding_dim (int): Dimension of the output embeddings
        """
        super(FeatureExtractor, self).__init__()
        
        # Load pretrained ResNet18 (support both weights API and legacy pretrained)
        self.resnet = _load_resnet18(pretrained)
        
        # Remove the final fully connected layer to get embeddings
        # The output dimension of ResNet18 before fc layer is 512
        self.features = nn.Sequential(*list(self.resnet.children())[:-1])
        
        # Add an adaptive average pooling layer to ensure consistent output size
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Final embedding layer (identity if using ResNet18 as-is)
        self.embedding_layer = nn.Identity()
        
    def forward(self, x):
        """
        Forward pass to extract features.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, channels, height, width)
            
        Returns:
            torch.Tensor: Embedding vectors of shape (batch_size, embedding_dim)
        """
        # Extract features through the backbone
        features = self.features(x)
        
        # Adaptive average pooling to ensure consistent size
        features = self.adaptive_pool(features)
        
        # Flatten to (batch_size, embedding_dim)
        embeddings = torch.flatten(features, 1)
        
        # Apply final embedding transformation
        embeddings = self.embedding_layer(embeddings)
        
        return embeddings
    
    def extract_features(self, x):
        """
        Convenience method to extract features with evaluation mode.
        
        Args:
            x (torch.Tensor): Input tensor
            
        Returns:
            numpy.ndarray: Embedding vectors as numpy array
        """
        self.eval()
        with torch.no_grad():
            embeddings = self.forward(x)
            return embeddings.cpu().numpy()


def create_simple_cnn_feature_extractor(input_channels=3, embedding_dim=128):
    """
    Create a simple CNN feature extractor as an alternative to ResNet.
    
    Args:
        input_channels (int): Number of input channels
        embedding_dim (int): Dimension of output embeddings
        
    Returns:
        nn.Module: Simple CNN feature extractor
    """
    class SimpleCNN(nn.Module):
        def __init__(self, input_channels=3, embedding_dim=128):
            super(SimpleCNN, self).__init__()
            
            self.conv_layers = nn.Sequential(
                nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2, 2),
                
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2, 2),
                
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2, 2),
                
                nn.Conv2d(128, 256, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((1, 1))  # Ensure consistent output size
            )
            
            self.fc = nn.Sequential(
                nn.Flatten(),
                nn.Linear(256, embedding_dim),
                nn.ReLU(inplace=True)
            )
            
        def forward(self, x):
            x = self.conv_layers(x)
            x = self.fc(x)
            return x
    
    return SimpleCNN(input_channels, embedding_dim)


def _load_resnet18(pretrained=True):
    """Load ResNet18 with optional pretrained weights (handles old and new torchvision API)."""
    if _HAS_WEIGHTS_API:
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        return models.resnet18(weights=weights)
    return models.resnet18(pretrained=pretrained)


def get_original_resnet18(pretrained=True):
    """
    Return the original (full) ResNet18 model with the classification layer intact.
    Output is 1000-dimensional logits (e.g. ImageNet classes), not embeddings.

    Args:
        pretrained (bool): Whether to use pretrained ImageNet weights.

    Returns:
        nn.Module: Full ResNet18 model (conv backbone + fc layer).
    """
    return _load_resnet18(pretrained)


def plot_model_architecture(save_path=None, model_type='original'):
    """
    Plot the ResNet18 architecture as a block diagram (graph).

    Args:
        save_path (str, optional): Path to save the figure (e.g. 'outputs/model_architecture.png').
        model_type (str): 'original' for full ResNet18, 'feature_extractor' for backbone only.

    Returns:
        matplotlib.figure.Figure: The figure (if save_path not given, caller can show/save).
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    # ResNet18 block structure for the graph
    blocks_original = [
        'Input\n(3×224×224)',
        'Conv2d 7×7\n+ BN + ReLU',
        'MaxPool',
        'Layer1\n(×2 blocks)',
        'Layer2\n(×2 blocks)',
        'Layer3\n(×2 blocks)',
        'Layer4\n(×2 blocks)',
        'AdaptiveAvgPool2d',
        'Flatten',
        'Linear(512→1000)',
        'Output\n(1000 classes)',
    ]
    blocks_fe = [
        'Input\n(3×224×224)',
        'Conv2d 7×7\n+ BN + ReLU',
        'MaxPool',
        'Layer1\n(×2 blocks)',
        'Layer2\n(×2 blocks)',
        'Layer3\n(×2 blocks)',
        'Layer4\n(×2 blocks)',
        'AdaptiveAvgPool2d',
        'Embedding\n(512-dim)',
    ]
    blocks = blocks_original if model_type == 'original' else blocks_fe

    fig, ax = plt.subplots(figsize=(max(10, len(blocks) * 1.1), 5))
    ax.set_xlim(-0.5, len(blocks) - 0.5)
    ax.set_ylim(-0.35, 0.35)
    ax.axis('off')

    box_w, box_h = 0.85, 0.22
    for i, label in enumerate(blocks):
        x = i
        rect = mpatches.FancyBboxPatch(
            (x - box_w / 2, -box_h / 2), box_w, box_h,
            boxstyle="round,pad=0.02", linewidth=1.5,
            edgecolor='#2e86ab', facecolor='#a8dadc', alpha=0.95
        )
        ax.add_patch(rect)
        ax.text(x, 0, label, ha='center', va='center', fontsize=7, wrap=True)
        if i < len(blocks) - 1:
            ax.annotate('', xy=(x + box_w / 2 + 0.06, 0), xytext=(x + box_w / 2, 0),
                        arrowprops=dict(arrowstyle='->', color='#1d3557', lw=1.5))

    title = 'ResNet18 (Original Model)' if model_type == 'original' else 'ResNet18 Feature Extractor (Backbone Only)'
    ax.set_title(title, fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save_path:
        import os
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        return None
    return fig


def get_feature_extractor(feature_extractor_type='resnet', **kwargs):
    """
    Factory function to get a feature extractor of specified type.
    
    Args:
        feature_extractor_type (str): Type of feature extractor ('resnet' or 'simple_cnn')
        **kwargs: Additional arguments for the feature extractor
        
    Returns:
        nn.Module: Feature extractor model
    """
    if feature_extractor_type == 'resnet':
        return FeatureExtractor(**kwargs)
    elif feature_extractor_type == 'simple_cnn':
        return create_simple_cnn_feature_extractor(**kwargs)
    else:
        raise ValueError(f"Unknown feature extractor type: {feature_extractor_type}")


if __name__ == "__main__":
    # Example usage
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create feature extractor
    extractor = FeatureExtractor(pretrained=True)
    extractor.to(device)
    
    # Test with random input
    dummy_input = torch.randn(4, 3, 224, 224).to(device)  # Batch of 4 RGB images
    
    # Extract features
    features = extractor(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output features shape: {features.shape}")
    
    # Convert to numpy
    features_np = extractor.extract_features(dummy_input)
    print(f"Numpy features shape: {features_np.shape}")