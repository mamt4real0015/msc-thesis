"""
Neural Network Architectures for Formal Verification
Based on thesis Section 3.7 - Model Development Strategy

Three architectures designed to study the relationship between
network complexity and verification tractability:
1. Small MLP (3-layer) - Baseline for verification
2. Medium CNN (2 conv layers) - Image classification
3. Large ResNet (reduced depth) - Push solver limits

All architectures use ReLU activation for SMT solver compatibility.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional


class SmallMLP(nn.Module):
    """
    Small Multi-Layer Perceptron (3 hidden layers)

    Architecture designed for:
    - Fast verification with complete solvers
    - Baseline performance measurement
    - MNIST digit classification

    Input: Flattened 28x28 image (784 features)
    Output: 10 class probabilities
    """

    def __init__(
        self,
        input_size: int = 784,
        hidden_sizes: List[int] = [256, 128, 64],
        num_classes: int = 10,
    ):
        super(SmallMLP, self).__init__()
        self.input_size = input_size
        self.num_classes = num_classes

        layers = []
        prev_size = input_size

        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())  # ReLU for verification compatibility
            prev_size = hidden_size

        layers.append(nn.Linear(prev_size, num_classes))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Flatten input for MLP
        x = x.view(x.size(0), -1)
        return self.network(x)

    def get_relu_count(self) -> int:
        """Count number of ReLU neurons for verification complexity estimation."""
        count = 0
        for name, module in self.named_modules():
            if isinstance(module, nn.ReLU):
                # Count neurons in preceding linear layer
                pass
        # Manual count based on architecture
        return sum([256, 128, 64])  # Hidden layer sizes


class MediumCNN(nn.Module):
    """
    Medium Convolutional Neural Network (2 conv layers)

    Architecture designed for:
    - Image classification (MNIST, GTSRB)
    - Balance between accuracy and verification tractability
    - Testing abstract interpretation methods

    Supports both MNIST (1 channel) and GTSRB (3 channels).
    """

    def __init__(
        self,
        input_channels: int = 1,
        input_size: int = 28,
        num_classes: int = 10,
        conv_channels: List[int] = [32, 64],
        fc_sizes: List[int] = [256, 128],
    ):
        super(MediumCNN, self).__init__()
        self.input_channels = input_channels
        self.input_size = input_size
        self.num_classes = num_classes

        # Convolutional layers
        self.conv1 = nn.Conv2d(input_channels, conv_channels[0], kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(conv_channels[0], conv_channels[1], kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)

        # Calculate flattened size after convolutions
        # After 2 pooling layers: input_size -> input_size/4
        conv_output_size = (input_size // 4) ** 2 * conv_channels[1]

        # Fully connected layers
        self.fc1 = nn.Linear(conv_output_size, fc_sizes[0])
        self.fc2 = nn.Linear(fc_sizes[0], fc_sizes[1])
        self.fc3 = nn.Linear(fc_sizes[1], num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Conv block 1
        x = self.pool(F.relu(self.conv1(x)))
        # Conv block 2
        x = self.pool(F.relu(self.conv2(x)))
        # Flatten
        x = x.view(x.size(0), -1)
        # FC layers
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

    def get_relu_count(self) -> int:
        """Estimate number of ReLU activations."""
        # Conv layers: channels * spatial_size
        conv1_relus = 32 * (self.input_size // 2) ** 2
        conv2_relus = 64 * (self.input_size // 4) ** 2
        fc_relus = 256 + 128
        return conv1_relus + conv2_relus + fc_relus


class BasicBlock(nn.Module):
    """Basic residual block for ResNet."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class LargeResNet(nn.Module):
    """
    Reduced-depth ResNet for verification experiments.

    Architecture designed to:
    - Push existing solvers to their limits
    - Test scalability of verification methods
    - Achieve high accuracy on complex datasets (GTSRB)

    Note: Standard ResNet-18/50 are too large for current verification tools.
    This reduced version maintains residual connections while being verifiable.
    """

    def __init__(
        self,
        input_channels: int = 3,
        num_classes: int = 43,
        num_blocks: List[int] = [2, 2],  # Reduced from [2,2,2,2]
    ):
        super(LargeResNet, self).__init__()
        self.in_channels = 16

        self.conv1 = nn.Conv2d(input_channels, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)

        self.layer1 = self._make_layer(16, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(32, num_blocks[1], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(32, num_classes)

    def _make_layer(self, out_channels: int, num_blocks: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(BasicBlock(self.in_channels, out_channels, stride))
            self.in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.avgpool(out)
        out = out.view(out.size(0), -1)
        out = self.fc(out)
        return out


class VerificationFriendlyMLP(nn.Module):
    """
    MLP specifically designed for verification experiments.

    Features:
    - No batch normalization (deterministic inference)
    - No dropout (deterministic inference)
    - Pure ReLU activations
    - Configurable layer sizes for scalability studies
    """

    def __init__(
        self,
        input_size: int,
        hidden_sizes: List[int],
        num_classes: int,
    ):
        super(VerificationFriendlyMLP, self).__init__()

        self.layers = nn.ModuleList()
        prev_size = input_size

        for hidden_size in hidden_sizes:
            self.layers.append(nn.Linear(prev_size, hidden_size))
            prev_size = hidden_size

        self.output = nn.Linear(prev_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        for layer in self.layers:
            x = F.relu(layer(x))
        return self.output(x)

    def get_weights_biases(self) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """Extract weights and biases for verification tools."""
        params = []
        for layer in self.layers:
            params.append((layer.weight.data, layer.bias.data))
        params.append((self.output.weight.data, self.output.bias.data))
        return params


def create_model(
    architecture: str,
    input_channels: int = 1,
    input_size: int = 28,
    num_classes: int = 10,
) -> nn.Module:
    """
    Factory function to create models based on architecture name.

    Args:
        architecture: One of 'small_mlp', 'medium_cnn', 'large_resnet', 'verification_mlp'
        input_channels: Number of input channels (1 for MNIST, 3 for GTSRB)
        input_size: Spatial dimension of input (28 for MNIST, 32 for GTSRB)
        num_classes: Number of output classes

    Returns:
        Initialized neural network model
    """
    if architecture == "small_mlp":
        input_dim = input_channels * input_size * input_size
        return SmallMLP(input_size=input_dim, num_classes=num_classes)

    elif architecture == "medium_cnn":
        return MediumCNN(
            input_channels=input_channels,
            input_size=input_size,
            num_classes=num_classes,
        )

    elif architecture == "large_resnet":
        return LargeResNet(
            input_channels=input_channels,
            num_classes=num_classes,
        )

    elif architecture == "verification_mlp":
        input_dim = input_channels * input_size * input_size
        return VerificationFriendlyMLP(
            input_size=input_dim,
            hidden_sizes=[128, 64],  # Smaller for faster verification
            num_classes=num_classes,
        )

    else:
        raise ValueError(f"Unknown architecture: {architecture}")


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters in the model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def estimate_verification_complexity(model: nn.Module) -> dict:
    """
    Estimate verification complexity based on model architecture.

    Returns dictionary with:
    - num_parameters: Total parameters
    - num_relu: Estimated ReLU activations (key for SMT solving)
    - estimated_difficulty: Qualitative estimate
    """
    num_params = count_parameters(model)

    # Count ReLU activations
    num_relu = 0
    if hasattr(model, "get_relu_count"):
        num_relu = model.get_relu_count()
    else:
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                num_relu += module.out_features
            elif isinstance(module, nn.Conv2d):
                # Approximation: depends on input spatial size
                num_relu += module.out_channels * 100  # Rough estimate

    # Difficulty estimation based on ReLU count
    if num_relu < 500:
        difficulty = "Easy"
    elif num_relu < 2000:
        difficulty = "Medium"
    elif num_relu < 10000:
        difficulty = "Hard"
    else:
        difficulty = "Very Hard (may timeout)"

    return {
        "num_parameters": num_params,
        "num_relu": num_relu,
        "estimated_difficulty": difficulty,
    }
