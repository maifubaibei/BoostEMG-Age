# EMG-Based Age Classification Using Hand-Crafted Features

This repository contains the code for the paper:
**"Hand-Crafted EMG Features with Gradient Boosting Outperform Deep Learning
Transfer Learning for Age Classification"**

## Key Results

| Method | Accuracy | Std | F1-Score | AUC |
|--------|----------|-----|----------|-----|
| Optimized GradientBoosting | 86.93% | 2.00% | 0.881 | 0.931 |
| Optimized RandomForest | 82.93% | 1.91% | 0.842 | - |
| Baseline GradientBoosting | 79.33% | 4.36% | - | 0.847 |
| Deep Learning Transfer Learning | 49.33% | 6.80% | - | 0.502 |

**Statistical Significance**:
- McNemar's test: χ²(1) = 243.0, p < 0.001
- Cohen's d = 25.20 (large effect)
- 95% CI: [85.89, 86.76]

## Top Features

1. RMS (Channel 5) - importance = 0.0403
2. Global Kurtosis - importance = 0.0306
3. Spectral Entropy (Channel 3) - importance = 0.0299
4. Median Frequency (Channel 7) - importance = 0.0268
5. MAV (Channel 2) - importance = 0.0263

## Dataset

**BHaM (Biomechanics Hand Modeling) Dataset**:
- 30 participants (15 young ≤40 years, 15 old >40 years)
- 10 EMG channels, 2000 Hz sampling rate
- 750 samples (25 windows per participant)

**Reference**:
```bibtex
@dataset{bham2023,
  author = {Goen, A. and Cameron, T.},
  title = {Biomechanics Hand Modeling Dataset},
  year = {2023},
  publisher = {figshare},
  doi = {10.6084/m9.figshare.24044205.v1}
}
```

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```bash
# Run the main experiment (generates 86.93% accuracy)
python experiments/baseline_analysis.py

# Generate statistical analysis
python experiments/statistical_analysis.py

# Generate paper figures
python experiments/generate_figures.py

# Analyze dataset
python experiments/data_analysis.py
```

## Project Structure

```
.
├── src/
│   ├── feature_extraction.py  # 255 EMG features
│   ├── models.py               # Deep learning models
│   └── utils.py                # Utility functions
├── experiments/
│   ├── baseline_analysis.py    # Main experiment
│   ├── statistical_analysis.py # Statistical tests
│   ├── generate_figures.py     # Figure generation
│   └── data_analysis.py        # Dataset analysis
├── results/
│   ├── optimization_results.json         # Core results
│   └── statistical_analysis_results.json # Statistical tests
├── figures/paper/           # All 6 paper figures
└── requirements.txt         # Python dependencies
```

## Feature Extraction

We extract **255 features** from each EMG window:

- **Time-domain** (20 per channel): RMS, MAV, IEMG, ZC, SSC, WL, Variance, STD, Skewness, Kurtosis, IQR, MAD, Wilson Amplitude, Mean Absolute Deviation
- **Frequency-domain** (6 per channel): Mean Frequency, Median Frequency, Spectral Power, Spectral Entropy, Peak Frequency, Frequency Ratio
- **Cross-channel** (45 total): Upper triangle of correlation matrix
- **Global** (10 total): Global RMS, STD, Total Power, SNR, CV, Skewness, Kurtosis, Energy, Average Power/Channel, Max Amplitude

Feature selection identifies the **top 100 features** using SelectKBest with F-statistic.

## Model Configuration

**GradientBoosting** (Optimized):
- n_estimators = 500
- max_depth = 7
- learning_rate = 0.05
- subsample = 0.8
- min_samples_split = 3
- min_samples_leaf = 1

**RandomForest** (Secondary):
- n_estimators = 500
- max_depth = 20
- max_features = sqrt
- class_weight = balanced

## Evaluation Protocol

- 5-fold stratified cross-validation
- 600 training samples, 150 test samples per fold
- Metrics: Accuracy, F1-score, Precision, Recall, AUC
- Statistical tests: McNemar's test, Paired t-tests, Cohen's d

## Citation

If you use this code or data, please cite:

```bibtex
@article{cai2026emg,
  title={Hand-Crafted EMG Features with Gradient Boosting Outperform Deep Learning Transfer Learning for Age Classification},
  author={Cai, Senlin and Fan, Xianghui and He, Zhixiong and Zhang, Hongjie and Chen, Zhongkai and Fu, Lihua and Liu, Meiding and Liu, Yu},
  journal={IEEE Transactions on Neural Systems and Rehabilitation Engineering},
  year={2026}
}
```

## License

MIT License

## Acknowledgments

This work uses the BHaM (Biomechanics Hand Modeling) dataset. We thank the original dataset creators and all participants.
