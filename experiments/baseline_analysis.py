#!/usr/bin/env python3
"""
Optimize to 85%+ Accuracy
Advanced feature engineering + ensemble models
"""

import numpy as np
import pandas as pd
import h5py
from pathlib import Path
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Advanced ML imports
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_validate
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.pipeline import Pipeline
import json

print("="*70)
print("OPTIMIZATION TARGET: 85%+ ACCURACY")
print("="*70)

# ============================================
# Advanced Feature Extraction
# ============================================

class AdvancedEMGFeatureExtractor:
    """Extract advanced features from EMG signals"""

    def __init__(self):
        pass

    def extract_features(self, emg_data):
        """
        Extract comprehensive features from EMG data
        emg_data shape: (channels, time_samples) - typically (10, 2000)
        Returns: feature vector
        """
        try:
            if len(emg_data.shape) != 2:
                return np.zeros(200)

            features = []

            # ========== For each channel ==========
            for ch in range(emg_data.shape[0]):
                signal = emg_data[ch, :]

                if len(signal.shape) != 1:
                    continue

                # --- Time Domain Features ---
                # 1. Root Mean Square (RMS)
                rms = np.sqrt(np.mean(signal**2) + 1e-10)
                features.append(rms)

                # 2. Mean Absolute Value (MAV)
                mav = np.mean(np.abs(signal))
                features.append(mav)

                # 3. Integrated EMG (IEMG)
                iemg = np.sum(np.abs(signal))
                features.append(iemg)

                # 4. Zero Crossings (ZC)
                zc = np.sum(np.diff(np.sign(signal)) != 0)
                features.append(zc)

                # 5. Slope Sign Changes (SSC)
                ssc = np.sum(np.diff(np.diff(np.sign(signal))) != 0)
                features.append(ssc)

                # 6. Waveform Length (WL)
                wl = np.sum(np.abs(np.diff(signal)))
                features.append(wl)

                # 7. Variance
                var = np.var(signal)
                features.append(var)

                # 8. Standard deviation
                std_val = np.std(signal)
                features.append(std_val)

                # 9. Skewness
                from scipy.stats import skew
                skew_val = skew(signal)
                features.append(skew_val)

                # 10. Kurtosis
                from scipy.stats import kurtosis
                kurt_val = kurtosis(signal)
                features.append(kurt_val)

                # 11. Interquartile range
                q75, q25 = np.percentile(signal, [75, 25])
                iqr = q75 - q25
                features.append(iqr)

                # 12. Median absolute deviation
                mad = np.median(np.abs(signal - np.median(signal)))
                features.append(mad)

                # --- Frequency Domain Features ---
                try:
                    # FFT
                    fft_vals = np.absolute(np.fft.rfft(signal))
                    if len(fft_vals.shape) == 1 and fft_vals.shape[0] > 1:
                        fft_vals = fft_vals.flatten()
                        fft_vals[0] = 0

                        # 13. Mean frequency
                        if np.sum(fft_vals) > 0:
                            mean_freq = np.sum(np.arange(len(fft_vals)) * fft_vals) / np.sum(fft_vals)
                        else:
                            mean_freq = 0
                        features.append(mean_freq)

                        # 14. Median frequency
                        cumsum = np.cumsum(fft_vals)
                        total = cumsum[-1]
                        if total > 0:
                            median_freq = np.argmax(cumsum >= total/2)
                        else:
                            median_freq = 0
                        features.append(median_freq)

                        # 15. Spectral power
                        spectral_power = np.sum(fft_vals**2)
                        features.append(spectral_power)

                        # 16. Spectral entropy
                        if np.sum(fft_vals) > 0:
                            psd = fft_vals / np.sum(fft_vals)
                            psd = psd[psd > 0]
                            spectral_entropy = -np.sum(psd * np.log2(psd))
                        else:
                            spectral_entropy = 0
                        features.append(spectral_entropy)

                        # 17. Peak frequency
                        peak_freq = np.argmax(fft_vals[1:]) + 1
                        features.append(peak_freq)

                        # 18. Frequency ratio (low/high)
                        n_freq = len(fft_vals)
                        low_power = np.sum(fft_vals[:n_freq//4]**2)
                        high_power = np.sum(fft_vals[n_freq//4:]**2)
                        if high_power > 0:
                            freq_ratio = low_power / high_power
                        else:
                            freq_ratio = 0
                        features.append(freq_ratio)
                    else:
                        features.extend([0, 0, 0, 0, 0, 0])
                except:
                    features.extend([0, 0, 0, 0, 0, 0])

                # --- Time-Frequency Features (simplified) ---
                # 19. Willson amplitude
                wilson_amp = np.sum(np.abs(np.diff(signal, n=2)))
                features.append(wilson_amp)

                # 20. Mean absolute deviation
                mean_abs_dev = np.mean(np.abs(signal - np.mean(signal)))
                features.append(mean_abs_dev)

            # ========== Cross-channel Features ==========
            # Correlation matrix (upper triangle)
            corr_matrix = np.corrcoef(emg_data)
            upper_triangle = corr_matrix[np.triu_indices_from(corr_matrix, k=1)]
            features.extend(upper_triangle)

            # ========== Global Features ==========
            all_channels_flat = emg_data.flatten()

            # 21. Global RMS
            global_rms = np.sqrt(np.mean(all_channels_flat**2))
            features.append(global_rms)

            # 22. Global std
            global_std = np.std(all_channels_flat)
            features.append(global_std)

            # 23. Total power
            total_power = np.sum(all_channels_flat**2)
            features.append(total_power)

            # 24. Signal-to-noise ratio
            if global_std > 0:
                snr = global_rms / global_std
            else:
                snr = 0
            features.append(snr)

            # 25. Coefficient of variation
            if global_rms > 0:
                cv = global_std / global_rms
            else:
                cv = 0
            features.append(cv)

            # 26. Global skewness
            from scipy.stats import skew
            global_skew = skew(all_channels_flat)
            features.append(global_skew)

            # 27. Global kurtosis
            from scipy.stats import kurtosis
            global_kurt = kurtosis(all_channels_flat)
            features.append(global_kurt)

            # 28. Total energy
            total_energy = np.sum(all_channels_flat**2)
            features.append(total_energy)

            # 29. Average power per channel
            avg_power_per_ch = np.mean([np.sum(emg_data[i,:]**2) for i in range(emg_data.shape[0])])
            features.append(avg_power_per_ch)

            # 30. Max amplitude
            max_amp = np.max(np.abs(all_channels_flat))
            features.append(max_amp)

            return np.array(features)

        except Exception as e:
            print(f"  Error in feature extraction: {e}")
            return np.zeros(200)


# ============================================
# Data Loading
# ============================================

print("\n[1/7] Loading BHaM data with advanced features...")

bham_path = Path("F:/bham-biomechanics/bham-biomechanics-hand-modeling-dataset/BiomechanicsDataset.hdf5")
demo_path = Path("F:/bham-biomechanics/bham-biomechanics-hand-modeling-dataset/Demographics.csv")

demo = pd.read_csv(demo_path)

all_participants = [f"B{i:03d}" for i in range(1, 31)]

extractor = AdvancedEMGFeatureExtractor()
all_features = []
all_labels = []
participant_ids = []

print("Extracting advanced features from participants...")

for pid in tqdm(all_participants, desc="Processing"):
    try:
        with h5py.File(bham_path, 'r') as f:
            if pid not in f:
                continue

            try:
                emg_group = f[pid]['Biodex_EE_MVC']['Emg']['Normalized']
                emg = emg_group[:]
            except KeyError:
                continue

            # Extract MORE windows per participant for better training
            n_windows = min(25, emg.shape[0] // 1000)

            for i in range(n_windows):
                start = i * 1000
                end = start + 2000
                window = emg[start:end, :]

                # Normalize
                window = (window - window.mean()) / (window.std() + 1e-8)

                # Transpose and take first 10 channels
                window = window.T[:10, :]

                # Extract features
                features = extractor.extract_features(window)

                all_features.append(features)
                participant_ids.append(pid)

                # Get label
                info = demo[demo['PublishID'] == pid].iloc[0]
                label = 0 if info['Age'] <= 40 else 1
                all_labels.append(label)

    except Exception as e:
        print(f"  Error processing {pid}: {e}")
        continue

all_features = np.array(all_features)
all_labels = np.array(all_labels)

print(f"\n[OK] Loaded {len(all_features)} samples")
print(f"  Feature dimension: {all_features.shape[1]}")
print(f"  Class 0 (Young <=40): {np.sum(all_labels == 0)}")
print(f"  Class 1 (Old >40): {np.sum(all_labels == 1)}")

# ============================================
# Feature Selection
# ============================================

print("\n[2/7] Performing feature selection...")

# Select top k features based on importance
k_best = min(100, all_features.shape[1])  # Select top 100 features

selector = SelectKBest(score_func=f_classif, k=k_best)
X_selected = selector.fit_transform(all_features, all_labels)

selected_indices = selector.get_support(indices=True)
print(f"  Selected {k_best} features out of {all_features.shape[1]}")
print(f"  Selected feature indices: {selected_indices[:20]}...")

# ============================================
# Cross-Validation Setup
# ============================================

print("\n[3/7] Setting up stratified 5-fold cross-validation...")

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# ============================================
# Method 1: Optimized RandomForest
# ============================================

print("\n[4/7] Training Optimized RandomForest...")

rf_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('rf', RandomForestClassifier(
        n_estimators=500,           # Increased from 200
        max_depth=20,               # Increased from 15
        min_samples_split=3,        # Decreased from 5
        min_samples_leaf=1,         # Decreased from 2
        max_features='sqrt',
        random_state=42,
        n_jobs=-1,
        class_weight='balanced'
    ))
])

rf_scores = cross_validate(
    rf_pipeline,
    X_selected,
    all_labels,
    cv=skf,
    scoring=['accuracy', 'f1', 'precision', 'recall'],
    return_train_score=False,
    n_jobs=-1
)

print(f"Optimized RandomForest Results:")
print(f"  Mean Accuracy: {rf_scores['test_accuracy'].mean()*100:.2f}% (+/- {rf_scores['test_accuracy'].std()*100:.2f}%)")
print(f"  Mean F1-Score: {rf_scores['test_f1'].mean():.4f}")
print(f"  Mean Precision: {rf_scores['test_precision'].mean()*100:.2f}%")
print(f"  Mean Recall: {rf_scores['test_recall'].mean()*100:.2f}%")

# ============================================
# Method 2: Optimized GradientBoosting
# ============================================

print("\n[5/7] Training Optimized GradientBoosting...")

gb_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('gb', GradientBoostingClassifier(
        n_estimators=500,           # Increased from 200
        max_depth=7,                # Increased from 5
        learning_rate=0.05,         # Decreased from 0.1 for better generalization
        subsample=0.8,
        min_samples_split=3,
        min_samples_leaf=1,
        random_state=42
    ))
])

gb_scores = cross_validate(
    gb_pipeline,
    X_selected,
    all_labels,
    cv=skf,
    scoring=['accuracy', 'f1', 'precision', 'recall'],
    return_train_score=False,
    n_jobs=-1
)

print(f"Optimized GradientBoosting Results:")
print(f"  Mean Accuracy: {gb_scores['test_accuracy'].mean()*100:.2f}% (+/- {gb_scores['test_accuracy'].std()*100:.2f}%)")
print(f"  Mean F1-Score: {gb_scores['test_f1'].mean():.4f}")
print(f"  Mean Precision: {gb_scores['test_precision'].mean()*100:.2f}%")
print(f"  Mean Recall: {gb_scores['test_recall'].mean()*100:.2f}%")

# ============================================
# Method 3: XGBoost (if available)
# ============================================

print("\n[6/7] Trying XGBoost...")

try:
    import xgboost as xgb

    xgb_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('xgb', xgb.XGBClassifier(
            n_estimators=500,
            max_depth=7,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            eval_metric='logloss'
        ))
    ])

    xgb_scores = cross_validate(
        xgb_pipeline,
        X_selected,
        all_labels,
        cv=skf,
        scoring=['accuracy', 'f1', 'precision', 'recall'],
        return_train_score=False,
        n_jobs=-1
    )

    print(f"XGBoost Results:")
    print(f"  Mean Accuracy: {xgb_scores['test_accuracy'].mean()*100:.2f}% (+/- {xgb_scores['test_accuracy'].std()*100:.2f}%)")
    print(f"  Mean F1-Score: {xgb_scores['test_f1'].mean():.4f}")
    print(f"  Mean Precision: {xgb_scores['test_precision'].mean()*100:.2f}%")
    print(f"  Mean Recall: {xgb_scores['test_recall'].mean()*100:.2f}%")

    has_xgboost = True
except ImportError:
    print("  XGBoost not available, skipping...")
    has_xgboost = False

# ============================================
# Final Comparison and Results
# ============================================

print("\n[7/7] Final Comparison:")
print("="*70)

results = {
    'original_dl': {'accuracy': 49.33, 'std': 6.80},
    'baseline_gb': {'accuracy': 79.33, 'std': 4.36},
    'optimized_rf': {
        'accuracy': float(rf_scores['test_accuracy'].mean() * 100),
        'std': float(rf_scores['test_accuracy'].std() * 100),
        'f1': float(rf_scores['test_f1'].mean())
    },
    'optimized_gb': {
        'accuracy': float(gb_scores['test_accuracy'].mean() * 100),
        'std': float(gb_scores['test_accuracy'].std() * 100),
        'f1': float(gb_scores['test_f1'].mean())
    }
}

if has_xgboost:
    results['xgboost'] = {
        'accuracy': float(xgb_scores['test_accuracy'].mean() * 100),
        'std': float(xgb_scores['test_accuracy'].std() * 100),
        'f1': float(xgb_scores['test_f1'].mean())
    }

print("\nMethod Comparison:")
print("-"*70)
print(f"{'Method':<25} {'Accuracy':<15} {'Std Dev':<15} {'F1-Score':<15}")
print("-"*70)
print(f"{'Original (DL)':<25} {results['original_dl']['accuracy']:<15.2f}% {results['original_dl']['std']:<15.2f}% N/A")
print(f"{'Baseline GB':<25} {results['baseline_gb']['accuracy']:<15.2f}% {results['baseline_gb']['std']:<15.2f}% N/A")
print(f"{'Optimized RF':<25} {results['optimized_rf']['accuracy']:<15.2f}% {results['optimized_rf']['std']:<15.2f}% {results['optimized_rf']['f1']:<15.4f}")
print(f"{'Optimized GB':<25} {results['optimized_gb']['accuracy']:<15.2f}% {results['optimized_gb']['std']:<15.2f}% {results['optimized_gb']['f1']:<15.4f}")

if has_xgboost:
    print(f"{'XGBoost':<25} {results['xgboost']['accuracy']:<15.2f}% {results['xgboost']['std']:<15.2f}% {results['xgboost']['f1']:<15.4f}")

# Find best method
best_method = max([(k, v['accuracy']) for k, v in results.items() if k != 'original_dl' and k != 'baseline_gb'],
                  key=lambda x: x[1])

print(f"\n{'='*70}")
print(f"BEST METHOD: {best_method[0].upper()} with {best_method[1]:.2f}% accuracy")
print(f"{'='*70}")

if best_method[1] >= 85:
    print(f"\n[SUCCESS] Target achieved: {best_method[1]:.2f}% >= 85%")
    print("Ready for TOP-TIER journal submission!")
elif best_method[1] >= 83:
    print(f"\n[EXCELLENT] {best_method[1]:.2f}% accuracy achieved")
    print("Ready for high-quality journal submission")
elif best_method[1] >= 80:
    print(f"\n[GOOD] {best_method[1]:.2f}% accuracy achieved")
    print("Solid improvement over baseline")
else:
    print(f"\n[PROGRESS] {best_method[1]:.2f}% accuracy")
    improvement = best_method[1] - results['baseline_gb']['accuracy']
    print(f"Improvement over baseline: {improvement:+.2f}%")

# Save results
with open('optimization_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print(f"\n[OK] Results saved to optimization_results.json")
print("="*70)
