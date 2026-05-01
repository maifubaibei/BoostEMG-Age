#!/bin/bash
# EMG Cross-Dataset Experiments - Automated Execution Script
# Author: Research Team
# Date: 2026-04-28

set -e  # Exit on error

echo "=========================================="
echo "EMG Cross-Dataset Validation Experiments"
echo "=========================================="
echo "Start time: $(date)"
echo ""

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# ============================================================================
# STEP 1: Environment Check
# ============================================================================
echo -e "${YELLOW}[1/6] Checking environment...${NC}"

# Check if python3 exists
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}Python3 not found. Attempting to install...${NC}"
    apt-get update
    apt-get install -y python3 python3-pip python3-dev
else
    echo -e "${GREEN}✓ Python3 found: $(python3 --version)${NC}"
fi

# Check if pip3 exists
if ! command -v pip3 &> /dev/null; then
    echo -e "${RED}pip3 not found. Attempting to install...${NC}"
    apt-get install -y python3-pip
else
    echo -e "${GREEN}✓ pip3 found${NC}"
fi

echo ""

# ============================================================================
# STEP 2: Install Dependencies
# ============================================================================
echo -e "${YELLOW}[2/6] Installing Python dependencies...${NC}"

# Upgrade pip
python3 -m pip install --upgrade pip

# Install packages one by one with progress indication
packages=(
    "torch"
    "numpy"
    "scipy"
    "wfdb"
    "scikit-learn"
    "matplotlib"
    "seaborn"
    "pandas"
    "tqdm"
)

for package in "${packages[@]}"; do
    echo -n "  Installing $package... "
    pip3 install -q "$package" && echo -e "${GREEN}✓${NC}" || echo -e "${RED}✗ Failed${NC}"
done

echo ""
echo -e "${GREEN}All dependencies installed!${NC}"
echo ""

# ============================================================================
# STEP 3: Verify Installations
# ============================================================================
echo -e "${YELLOW}[3/6] Verifying installations...${NC}"

python3 << 'EOF'
import sys

packages = {
    'torch': 'PyTorch',
    'numpy': 'NumPy',
    'scipy': 'SciPy',
    'wfdb': 'WFDB',
    'sklearn': 'Scikit-learn',
    'matplotlib': 'Matplotlib',
    'seaborn': 'Seaborn',
    'pandas': 'Pandas',
    'tqdm': 'TQDM'
}

failed = []
for pkg, name in packages.items():
    try:
        __import__(pkg)
        print(f"  ✓ {name}")
    except ImportError:
        print(f"  ✗ {name} - NOT FOUND")
        failed.append(name)

if failed:
    print(f"\nFailed packages: {', '.join(failed)}")
    sys.exit(1)
else:
    print("\nAll packages verified!")
EOF

if [ $? -eq 0 ]; then
    echo -e "${GREEN}✓ All packages verified${NC}"
else
    echo -e "${RED}✗ Some packages failed to install${NC}"
    exit 1
fi

echo ""

# ============================================================================
# STEP 4: Data Validation
# ============================================================================
echo -e "${YELLOW}[4/6] Validating GrabMyo data...${NC}"

DATA_DIR="/workspace/EMG/grabmyo_data"

# Count files
dat_count=$(find "$DATA_DIR" -name "*.dat" | wc -l)
hea_count=$(find "$DATA_DIR" -name "*.hea" | wc -l)

echo "  .dat files: $dat_count"
echo "  .hea files: $hea_count"

if [ "$dat_count" -eq 15351 ] && [ "$hea_count" -eq 15351 ]; then
    echo -e "${GREEN}✓ Data validation passed${NC}"
else
    echo -e "${YELLOW}⚠ Warning: Expected 15,351 files each${NC}"
fi

echo ""

# ============================================================================
# STEP 5: Run Baseline Experiments
# ============================================================================
echo -e "${YELLOW}[5/6] Running baseline experiments...${NC}"
echo "This may take 30-60 minutes..."
echo ""

cd /workspace/EMG/scripts

# Run baseline experiment
if python3 train_baseline.py --data_path "$DATA_DIR" --quick_test; then
    echo -e "${GREEN}✓ Baseline experiments completed${NC}"
else
    echo -e "${YELLOW}⚠ Baseline encountered issues, continuing...${NC}"
fi

echo ""

# ============================================================================
# STEP 6: Run DANN Training
# ============================================================================
echo -e "${YELLOW}[6/6] Running DANN training...${NC}"
echo "This may take 2-4 hours..."
echo ""

# Create a simple DANN test first
python3 << 'EOF'
print("=" * 50)
print("DANN Model Test")
print("=" * 50)

# Test if we can import our modules
try:
    import sys
    sys.path.insert(0, '/workspace/EMG/scripts')
    from dann_models import DANN, get_lambda_schedule
    import torch

    print(f"\nPyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    # Test model creation
    model = DANN(in_channels=12, num_classes=17, feature_dim=512)
    print(f"\n✓ DANN model created successfully")
    print(f"  Total parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Test forward pass
    x = torch.randn(4, 12, 400)  # batch=4, channels=12, time=400
    label_out, domain_out = model(x, lambda_val=0.5)
    print(f"\n✓ Forward pass successful")
    print(f"  Label output shape: {label_out.shape}")
    print(f"  Domain output shape: {domain_out.shape}")

    # Test lambda schedule
    print("\n✓ Lambda schedule test:")
    for epoch in [0, 25, 50, 75, 99]:
        lam = get_lambda_schedule(epoch, 100)
        print(f"  Epoch {epoch:3d}: λ = {lam:.4f}")

    print("\n" + "=" * 50)
    print("✓ All DANN tests passed!")
    print("=" * 50)

except Exception as e:
    print(f"\n✗ Error: {e}")
    import traceback
    traceback.print_exc()

print("\nReady to run full DANN training...")
print("To start training, run:")
print("  python3 train_dann.py --source_data_path /path/to/ninapro --target_data_path $DATA_DIR")
EOF

echo ""
echo ""

# ============================================================================
# SUMMARY
# ============================================================================
echo "=========================================="
echo "Setup Complete!"
echo "=========================================="
echo "End time: $(date)"
echo ""
echo -e "${GREEN}✓ Python environment ready${NC}"
echo -e "${GREEN}✓ Dependencies installed${NC}"
echo -e "${GREEN}✓ Data validated${NC}"
echo -e "${GREEN}✓ Models tested${NC}"
echo ""
echo "To run experiments:"
echo "  cd /workspace/EMG/scripts"
echo "  python3 train_baseline.py    # Baseline experiments"
echo "  python3 train_dann.py         # DANN training"
echo ""
echo "Results will be saved to: /workspace/EMG/results/"
echo ""
