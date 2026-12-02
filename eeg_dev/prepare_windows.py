
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt, welch

# Find the eeg_dev folder
BASE_DIR = Path(__file__).resolve().parent

# EEG folders and their labels
folders = {
    "ADHD_part1": 1,
    "ADHD_part2": 1,
    "Control_part1": 0,
    "Control_part2": 0
}

# Count EEG recordings in each folder
for folder_name, label in folders.items():
    folder_path = BASE_DIR / folder_name

    files = list(folder_path.rglob("*.mat"))

    print(f"{folder_name}: {len(files)} recordings, Label: {label}")


# Sampling frequency
FS = 128

# Create our EEG band-pass filter
sos = butter(4, [1, 40], btype="bandpass",
             fs=FS, output="sos")


WINDOW_SAMPLES = 4 * FS


def extract_windows(file_path):
    data = loadmat(file_path)
    keys = [key for key in data if not key.startswith("__")]
    eeg = data[keys[0]].astype(float)

    # Filter the full recording along the time axis before cutting it.
    filtered = sosfiltfilt(sos, eeg, axis=0)

    for start in range(0, len(filtered) - WINDOW_SAMPLES + 1, WINDOW_SAMPLES):
        window = filtered[start:start + WINDOW_SAMPLES]
        features = []

        for channel in range(19):
            freqs, psd = welch(window[:, channel], fs=FS, nperseg=256)

            def band_power(low, high):
                mask = (freqs >= low) & (freqs < high)
                return np.trapz(psd[mask], freqs[mask])

            total_power = band_power(1, 40)
            theta = band_power(4, 8)
            alpha = band_power(8, 13)
            beta = band_power(13, 30)
            tbr = theta / beta if beta > 0 else 0

            features.extend([
                theta / total_power if total_power > 0 else 0,
                alpha / total_power if total_power > 0 else 0,
                beta / total_power if total_power > 0 else 0,
                tbr,
            ])

        yield features

X = []
y = []
groups = []
child_id = 0

for folder_name, label in folders.items():
    for file_path in sorted((BASE_DIR / folder_name).rglob("*.mat")):
        for features in extract_windows(file_path):
            X.append(features)
            y.append(label)
            groups.append(child_id)

        child_id += 1

X = np.asarray(X, dtype=float).reshape(-1, 76)
y = np.asarray(y, dtype=int)
groups = np.asarray(groups, dtype=int)

np.save(BASE_DIR / "X_windows.npy", X)
np.save(BASE_DIR / "y_windows.npy", y)
np.save(BASE_DIR / "groups_windows.npy", groups)

print("X shape:", X.shape)
print("y shape:", y.shape)
print("Groups shape:", groups.shape)
print("Children represented:", np.unique(groups).size)