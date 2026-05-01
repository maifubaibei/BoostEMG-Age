"""Utility functions for EMG processing."""

import h5py
import numpy as np
from pathlib import Path

def load_bham_data(data_path, participants):
    """Load BHaM dataset from HDF5 file."""
    data_path = Path(data_path) / "BiomechanicsDataset.hdf5"

    all_data = []
    all_labels = []

    for pid in participants:
        try:
            with h5py.File(data_path, 'r') as f:
                emg_path = f"{pid}/Biodex_EE_MVC/Emg/Normalized"
                if emg_path in f:
                    emg_data = f[emg_path][:]
                    # Extract windows
                    window_size = 1000
                    n_windows = min(25, emg_data.shape[0] // window_size)

                    for i in range(n_windows):
                        window = emg_data[i*window_size:(i+1)*window_size, :]
                        all_data.append(window)
                        # Age label: 0 for young, 1 for old
                        age_group = 0 if int(pid) <= 15 else 1
                        all_labels.append(age_group)
        except Exception as e:
            print(f"Error loading {pid}: {e}")

    return np.array(all_data), np.array(all_labels)
