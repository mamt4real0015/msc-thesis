#!/bin/bash
# Installation script for Marabou neural network verifier

set -e  # Exit on error

echo "╔══════════════════════════════════════════════════════════════════╗"
echo "║           Installing Marabou Neural Network Verifier             ║"
echo "╚══════════════════════════════════════════════════════════════════╝"
echo ""

# Detect OS
if [[ "$OSTYPE" == "linux-gnu"* ]]; then
    OS="linux"
elif [[ "$OSTYPE" == "darwin"* ]]; then
    OS="macos"
else
    echo "Unsupported OS: $OSTYPE"
    exit 1
fi

echo "Detected OS: $OS"
echo ""

# Check Python version
PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}' | cut -d. -f1,2)
echo "Python version: $PYTHON_VERSION"

# Option 1: Try pip install (easiest)
echo ""
echo "Attempting to install maraboupy via pip..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

if python3 -m pip install maraboupy; then
    echo ""
    echo "✅ Marabou installed successfully via pip!"
    echo ""
    echo "Testing installation..."
    if python3 -c "import maraboupy; print('Import successful!')"; then
        echo ""
        echo "╔══════════════════════════════════════════════════════════════════╗"
        echo "║                    Installation Complete!                        ║"
        echo "╚══════════════════════════════════════════════════════════════════╝"
        echo ""
        echo "Usage:"
        echo "  python experiments/run_experiment.py --dataset mnist --use-smt"
        echo ""
        exit 0
    else
        echo "⚠️  Import test failed. Trying alternative installation..."
    fi
fi

# Option 2: Build from source
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Building Marabou from source..."
echo ""

# Create tools directory
mkdir -p ~/tools
cd ~/tools

# Check if already cloned
if [ -d "Marabou" ]; then
    echo "Marabou directory exists. Updating..."
    cd Marabou
    git pull
else
    echo "Cloning Marabou repository..."
    git clone https://github.com/NeuralNetworkVerification/Marabou.git
    cd Marabou
fi

# Install dependencies
if [[ "$OS" == "linux" ]]; then
    echo ""
    echo "Installing dependencies for Linux..."
    sudo apt-get update
    sudo apt-get install -y build-essential cmake libboost-all-dev
elif [[ "$OS" == "macos" ]]; then
    echo ""
    echo "Installing dependencies for macOS..."
    if ! command -v brew &> /dev/null; then
        echo "Homebrew not found. Please install Homebrew first:"
        echo "  /bin/bash -c \"\$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)\""
        exit 1
    fi
    brew install cmake boost
fi

# Build
echo ""
echo "Building Marabou (this may take several minutes)..."
mkdir -p build
cd build
cmake ..
make -j$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)

# Test binary
if [ -f "Marabou" ]; then
    echo ""
    echo "✅ Marabou binary built successfully!"
    echo "Binary location: $(pwd)/Marabou"

    # Add to PATH suggestion
    echo ""
    echo "To use Marabou CLI, add to your PATH:"
    echo "  export PATH=\$PATH:$(pwd)"
    echo ""
    echo "Or add to ~/.bashrc or ~/.zshrc"
else
    echo "❌ Build failed. Check errors above."
    exit 1
fi

# Try to build Python bindings
echo ""
echo "Building Python bindings..."
cd ..
cd maraboupy
if python3 setup.py install --user; then
    echo ""
    echo "✅ Python bindings installed!"
    python3 -c "import maraboupy; print('Import test successful!')"
else
    echo "⚠️  Python bindings build failed. You can still use the CLI."
fi

echo ""
echo "╔══════════════════════════════════════════════════════════════════╗"
echo "║                    Installation Complete!                        ║"
echo "╚══════════════════════════════════════════════════════════════════╝"
echo ""
echo "Marabou is now installed:"
echo "  - CLI: $(pwd)/build/Marabou"
echo "  - Python: Try 'import maraboupy'"
echo ""
echo "Next steps:"
echo "  1. Run: python experiments/run_experiment.py --dataset mnist --use-smt"
echo "  2. Check docs: https://github.com/NeuralNetworkVerification/Marabou"
echo ""
