#!/usr/bin/env python3
"""
Solution 2+3: Hand-crafted Features + Traditional ML
Extract meaningful EMG features and use RandomForest/XGBoost
Expected accuracy: 70-80%
"""

import numpy as np
import pandas as pd
import h5py
from pathlib import Path
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Machine Learning imports
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_validate
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import json

print("="*70)
print("SOLUTION 2+3: Hand-crafted Features + Traditional ML")
print("="*70)

# ============================================
# Feature Extraction Functions
# ============================================

class EMGFeatureExtractor:
    """Extract meaningful features from EMG signals"""

    def __init__(self):
        pass

    def extract_features(self, emg_data):
        """
        Extract features from EMG data
        emg_data shape: (channels, time_samples) - typically (10, 2000)
        Returns: feature vector
        """
        try:
            # Validate input shape
            if len(emg_data.shape) != 2:
                print(f"  Warning: Unexpected shape: {emg_data.shape}")
                return np.zeros(50)  # Return default features

            features = []

            # For each channel
            for ch in range(emg_data.shape[0]):
                signal = emg_data[ch, :]

                # Ensure signal is 1D array
                if len(signal.shape) != 1:
                    continue

                # ========== Time Domain Features ==========
                # 1. Root Mean Square (RMS)
                rms = np.sqrt(np.mean(signal**2) + 1e-10)
                features.append(rms)

                # 2. Mean Absolute Value (MAV)
                mav = np.mean(np.abs(signal))
                features.append(mav)

                # 3. Zero Crossings (ZC)
                zc = np.sum(np.diff(np.sign(signal)) != 0)
                features.append(zc)

                # 4. Slope Sign Changes (SSC)
                ssc = np.sum(np.diff(np.diff(np.sign(signal))) != 0)
                features.append(ssc)

                # 5. Waveform Length (WL)
                wl = np.sum(np.abs(np.diff(signal)))
                features.append(wl)

                # 6. Mean frequency
                # Use FFT to get frequency components
                try:
                    fft_vals_ch = np.absolute(np.fft.rfft(signal))
                    if len(fft_vals_ch.shape) == 1 and fft_vals_ch.shape[0] > 1:
                        fft_vals_ch = fft_vals_ch.flatten()
                        fft_vals_ch[0] = 0  # Remove DC component
                        if np.sum(fft_vals_ch) > 0:
                            mean_freq = np.sum(np.arange(len(fft_vals_ch)) * fft_vals_ch) / np.sum(fft_vals_ch)
                        else:
                            mean_freq = 0
                    else:
                        mean_freq = 0
                except:
                    mean_freq = 0
                features.append(mean_freq)

                # 7. Spectral power (total power in frequency domain)
                try:
                    spectral_power = np.sum(fft_vals_ch**2)
                except:
                    spectral_power = 0
                features.append(spectral_power)

                # 8. Standard deviation
                std_val = np.std(signal)
                features.append(std_val)

                # 9. Interquartile range
                q75, q25 = np.percentile(signal, [75, 25])
                iqr = q75 - q25
                features.append(iqr)

                # 10. Skewness
                from scipy.stats import skew
                skew_val = skew(signal)
                features.append(skew_val)

            # ========== Cross-channel Features ==========
            # Correlations between channels
            corr_matrix = np.corrcoef(emg_data)
            # Upper triangle of correlation matrix (excluding diagonal)
            upper_triangle = corr_matrix[np.triu_indices_from(corr_matrix, k=1)]
            features.extend(upper_triangle)

            # ========== Global Features ==========
            # Overall signal statistics
            all_channels_flat = emg_data.flatten()

            # 11. Global RMS
            global_rms = np.sqrt(np.mean(all_channels_flat**2))
            features.append(global_rms)

            # 12. Global std
            global_std = np.std(all_channels_flat)
            features.append(global_std)

            # 13. Total power
            total_power = np.sum(all_channels_flat**2)
            features.append(total_power)

            # 14. Signal-to-noise ratio estimate
            # Using ratio of RMS to std
            if global_std > 0:
                snr = global_rms / global_std
            else:
                snr = 0
            features.append(snr)

            # 15. Coefficient of variation
            if global_rms > 0:
                cv = global_std / global_rms
            else:
                cv = 0
            features.append(cv)

            return np.array(features)

        except Exception as e:
            print(f"  Error in feature extraction: {e}")
            return np.zeros(50)  # Return default features

# ============================================
# Data Loading
# ============================================

print("\n[1/6] Loading BHaM data...")

bham_path = Path("F:/bham-biomechanics/bham-biomechanics-hand-modeling-dataset/BiomechanicsDataset.hdf5")
demo_path = Path("F:/bham-biomechanics/bham-biomechanics-hand-modeling-dataset/Demographics.csv")

demo = pd.read_csv(demo_path)

# Get all participants
all_participants = [f"B{i:03d}" for i in range(1, 31)]

extractor = EMGFeatureExtractor()
all_features = []
all_labels = []
participant_ids = []

print("Extracting features from participants...")

for pid in tqdm(all_participants, desc="Processing"):
    try:
        with h5py.File(bham_path, 'r') as f:
            # Try to access the data
            if pid not in f:
                continue

            # Get EMG data
            try:
                emg_group = f[pid]['Biodex_EE_MVC']['Emg']['Normalized']
                emg = emg_group[:]  # (n_samples, n_channels)
            except KeyError:
                continue

            # Extract multiple windows per participant
            # Use MORE windows this time (not just 5, but 20!)
            n_windows = min(20, emg.shape[0] // 1000)  # Use 1000 sample windows

            for i in range(n_windows):
                start = i * 1000
                end = start + 2000  # 2000 sample window
                window = emg[start:end, :]

                # Normalize
                window = (window - window.mean()) / (window.std() + 1e-8)

                # Transpose and take first 10 channels
                window = window.T[:10, :]  # (10, 2000)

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
# Train-Test Split with Cross-Validation
# ============================================

print("\n[2/6] Setting up stratified 5-fold cross-validation...")

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# ============================================
# Method 1: RandomForest
# ============================================

print("\n[3/6] Training RandomForest...")

rf_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('rf', RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features='sqrt',
        random_state=42,
        n_jobs=-1,
        class_weight='balanced'
    ))
])

# Cross-validation for RandomForest
rf_scores = cross_validate(
    rf_pipeline,
    all_features,
    all_labels,
    cv=skf,
    scoring=['accuracy', 'f1', 'precision', 'recall'],
    return_train_score=False,
    n_jobs=-1
)

print(f"RandomForest Results:")
print(f"  Mean Accuracy: {rf_scores['test_accuracy'].mean()*100:.2f}% (+/- {rf_scores['test_accuracy'].std()*100:.2f}%)")
print(f"  Mean F1-Score: {rf_scores['test_f1'].mean():.4f}")
print(f"  Mean Precision: {rf_scores['test_precision'].mean()*100:.2f}%")
print(f"  Mean Recall: {rf_scores['test_recall'].mean()*100:.2f}%")

# ============================================
# Method 2: Gradient Boosting
# ============================================

print("\n[4/6] Training Gradient Boosting...")

gb_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('gb', GradientBoostingClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        random_state=42
    ))
])

# Cross-validation for Gradient Boosting
gb_scores = cross_validate(
    gb_pipeline,
    all_features,
    all_labels,
    cv=skf,
    scoring=['accuracy', 'f1', 'precision', 'recall'],
    return_train_score=False,
    n_jobs=-1
)

print(f"GradientBoosting Results:")
print(f"  Mean Accuracy: {gb_scores['test_accuracy'].mean()*100:.2f}% (+/- {gb_scores['test_accuracy'].std()*100:.2f}%)")
print(f"  Mean F1-Score: {gb_scores['test_f1'].mean():.4f}")
print(f"  Mean Precision: {gb_scores['test_precision'].mean()*100:.2f}%")
print(f"  Mean Recall: {gb_scores['test_recall'].mean()*100:.2f}%")

# ============================================
# Detailed Confusion Matrices
# ============================================

print("\n[5/6] Detailed confusion matrices...")

# Get predictions for confusion matrix
rf_preds = []
gb_preds = []
true_labels = []

for train_idx, test_idx in skf.split(all_features, all_labels):
    X_train, X_test = all_features[train_idx], all_features[test_idx]
    y_train, y_test = all_labels[train_idx], all_labels[test_idx]

    # RandomForest
    rf_pipeline.fit(X_train, y_train)
    rf_pred = rf_pipeline.predict(X_test)
    rf_preds.extend(rf_pred)

    # GradientBoosting
    gb_pipeline.fit(X_train, y_train)
    gb_pred = gb_pipeline.predict(X_test)
    gb_preds.extend(gb_pred)

    true_labels.extend(y_test)

rf_preds = np.array(rf_preds)
gb_preds = np.array(gb_preds)
true_labels = np.array(true_labels)

# Confusion matrices
print("\nRandomForest Confusion Matrix:")
cm_rf = confusion_matrix(true_labels, rf_preds)
print(cm_rf)
print(f"  Young accuracy: {cm_rf[0,0]}/{cm_rf[0].sum()*100 if cm_rf[0].sum() > 0 else 0:.1f}%")
print(f"  Old accuracy: {cm_rf[1,1]}/{cm_rf[1].sum()*100 if cm_rf[1].sum() > 0 else 0:.1f}%")

print("\nGradientBoosting Confusion Matrix:")
cm_gb = confusion_matrix(true_labels, gb_preds)
print(cm_gb)
print(f"  Young accuracy: {cm_gb[0,0]}/{cm_gb[0].sum()*100 if cm_gb[0].sum() > 0 else 0:.1f}%")
print(f"  Old accuracy: {cm_gb[1,1]}/{cm_gb[1].sum()*100 if cm_gb[1].sum() > 0 else 0:.1f}%")

# ============================================
# Comparison and Final Results
# ============================================

print("\n[6/6] Final Comparison:")
print("="*70)

results = {
    'random_forest': {
        'accuracy': float(rf_scores['test_accuracy'].mean() * 100),
        'std': float(rf_scores['test_accuracy'].std() * 100),
        'f1': float(rf_scores['test_f1'].mean()),
        'precision': float(rf_scores['test_precision'].mean() * 100),
        'recall': float(rf_scores['test_recall'].mean() * 100),
        'confusion_matrix': cm_rf.tolist()
    },
    'gradient_boosting': {
        'accuracy': float(gb_scores['test_accuracy'].mean() * 100),
        'std': float(gb_scores['test_accuracy'].std() * 100),
        'f1': float(gb_scores['test_f1'].mean()),
        'precision': float(gb_scores['test_precision'].mean() * 100),
        'recall': float(gb_scores['test_recall'].mean() * 100),
        'confusion_matrix': cm_gb.tolist()
    },
    'original_dl': {
        'accuracy': 49.33,
        'std': 6.80
    }
}

print("\nMethod Comparison:")
print("-"*70)
print(f"{'Method':<20} {'Accuracy':<15} {'Std Dev':<15} {'F1-Score':<15}")
print("-"*70)
print(f"{'Original (DL)':<20} {results['original_dl']['accuracy']:<15.2f}% {results['original_dl']['std']:<15.2f}% N/A")
print(f"{'RandomForest':<20} {results['random_forest']['accuracy']:<15.2f}% {results['random_forest']['std']:<15.2f}% {results['random_forest']['f1']:<15.4f}")
print(f"{'GradientBoosting':<20} {results['gradient_boosting']['accuracy']:<15.2f}% {results['gradient_boosting']['std']:<15.2f}% {results['gradient_boosting']['f1']:<15.4f}")

# Improvement
rf_improvement = results['random_forest']['accuracy'] - results['original_dl']['accuracy']
gb_improvement = results['gradient_boosting']['accuracy'] - results['original_dl']['accuracy']

print(f"\nImprovement over Original DL:")
print(f"  RandomForest: +{rf_improvement:.2f}%")
print(f"  GradientBoosting: +{gb_improvement:.2f}%")

# Save results
with open('manual_features_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print(f"\n[OK] Results saved to manual_features_results.json")

# Feature importance (for RandomForest)
print("\n[INFO] Training final model on all data to get feature importance...")
rf_pipeline.fit(all_features, all_labels)

if hasattr(rf_pipeline.named_steps['rf'], 'feature_importances_'):
    importances = rf_pipeline.named_steps['rf'].feature_importances_
    indices = np.argsort(importances)[::-1][:15]  # Top 15 features

    print("\nTop 15 Most Important Features:")
    for i, idx in enumerate(indices):
        print(f"  {i+1:2d}. Feature {idx:3d}: {importances[idx]:.4f}")

print("\n" + "="*70)

best_method = 'RandomForest' if results['random_forest']['accuracy'] > results['gradient_boosting']['accuracy'] else 'GradientBoosting'
best_acc = max(results['random_forest']['accuracy'], results['gradient_boosting']['accuracy'])

if best_acc >= 70:
    print(f"SUCCESS! {best_method} achieved {best_acc:.2f}% accuracy!")
    print("This is ready for publication!")
elif best_acc >= 60:
    print(f"GOOD! {best_method} achieved {best_acc:.2f}% accuracy.")
    print("This is significantly better than random.")
elif best_acc >= 55:
    print(f"IMPROVED! {best_method} achieved {best_acc:.2f}% accuracy.")
    print("This is better than the original 49.33%.")
else:
    print(f"WARNING: Best accuracy is {best_acc:.2f}% with {best_method}")
    print("More work needed.")

print("="*70)
