# EMG Cross-Dataset Experiments - Windows PowerShell Script
# Author: Research Team
# Date: 2026-04-28

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "EMG Cross-Dataset Validation Experiments" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Start time: $(Get-Date)"
Write-Host ""

# ============================================================================
# STEP 1: Check Python
# ============================================================================
Write-Host "[1/6] Checking Python installation..." -ForegroundColor Yellow

try {
    $pythonVersion = python --version 2>&1
    Write-Host "  ✓ Python found: $pythonVersion" -ForegroundColor Green
} catch {
    Write-Host "  ✗ Python not found!" -ForegroundColor Red
    Write-Host ""
    Write-Host "Please install Python from: https://www.python.org/downloads/" -ForegroundColor Yellow
    Write-Host "During installation, check 'Add Python to PATH'" -ForegroundColor Yellow
    exit 1
}

Write-Host ""

# ============================================================================
# STEP 2: Install Dependencies
# ============================================================================
Write-Host "[2/6] Installing Python dependencies..." -ForegroundColor Yellow

$packages = @(
    "torch",
    "numpy",
    "scipy",
    "wfdb",
    "scikit-learn",
    "matplotlib",
    "seaborn",
    "pandas",
    "tqdm"
)

foreach ($package in $packages) {
    Write-Host "  Installing $package..." -NoNewline
    $result = pip install $package 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Host " ✓" -ForegroundColor Green
    } else {
        Write-Host " ✗" -ForegroundColor Red
    }
}

Write-Host ""
Write-Host "All dependencies installed!" -ForegroundColor Green
Write-Host ""

# ============================================================================
# STEP 3: Verify Installations
# ============================================================================
Write-Host "[3/6] Verifying installations..." -ForegroundColor Yellow

python -c @"
import sys

packages = {
    'torch': 'PyTorch',
    'numpy': 'NumPy',
    'scipy': 'SciPy',
    'wfdb': 'WFDB',
    'sklearn': 'Scikit-learn',
    'matplotlib': 'Matplotlib',
    'seaborn': 'Seaborn',
    'pandas': 'Pandas'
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
"@

if ($LASTEXITCODE -eq 0) {
    Write-Host "✓ All packages verified" -ForegroundColor Green
} else {
    Write-Host "✗ Some packages failed" -ForegroundColor Red
    exit 1
}

Write-Host ""

# ============================================================================
# STEP 4: Data Path Check
# ============================================================================
Write-Host "[4/6] Checking data paths..." -ForegroundColor Yellow

if (Test-Path "EMG\grabmyo_data") {
    $datCount = (Get-ChildItem -Path "EMG\grabmyo_data" -Filter "*.dat" -Recurse).Count
    $heaCount = (Get-ChildItem -Path "EMG\grabmyo_data" -Filter "*.hea" -Recurse).Count
    Write-Host "  .dat files: $datCount"
    Write-Host "  .hea files: $heaCount"
    Write-Host "✓ Data found" -ForegroundColor Green
} else {
    Write-Host "  ⚠ GrabMyo data not found at EMG\grabmyo_data" -ForegroundColor Yellow
    Write-Host "  Please ensure data is in the correct location" -ForegroundColor Yellow
}

Write-Host ""

# ============================================================================
# STEP 5: Quick Model Test
# ============================================================================
Write-Host "[5/6] Testing DANN models..." -ForegroundColor Yellow

python EMG\scripts\dann_models.py 2>&1

Write-Host ""

# ============================================================================
# STEP 6: Ready to Run
# ============================================================================
Write-Host "[6/6] Ready to run experiments!" -ForegroundColor Green
Write-Host ""
Write-Host "To run experiments, execute:"
Write-Host "  cd EMG\scripts" -ForegroundColor Cyan
Write-Host "  python train_baseline.py" -ForegroundColor Cyan
Write-Host "  python train_dann.py" -ForegroundColor Cyan
Write-Host ""
Write-Host "========================================"
Write-Host "Setup complete!"
Write-Host "========================================"
Write-Host "End time: $(Get-Date)"
