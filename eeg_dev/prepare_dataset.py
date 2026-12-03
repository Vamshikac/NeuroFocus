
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


def extract_features(file_path):
    data = loadmat(file_path)

    keys = [k for k in data if not k.startswith("__")]
    eeg = data[keys[0]].astype(float)

    all_features = []

    # Process all 19 EEG channels
    for channel in range(19):
        signal = eeg[:, channel]

        filtered = sosfiltfilt(sos, signal)

        freqs, psd = welch(
            filtered,
            fs=FS,
            nperseg=256
        )

        def band_power(low, high):
            mask = (freqs >= low) & (freqs < high)
            return np.trapz(
                psd[mask],
                freqs[mask]
            )
        
        total_power = band_power(1, 40)
        theta = band_power(4, 8)
        alpha = band_power(8, 13)
        beta = band_power(13, 30)

        tbr = theta / beta if beta > 0 else 0

        relative_theta = theta / total_power if total_power > 0 else 0
        relative_alpha = alpha / total_power if total_power > 0 else 0
        relative_beta = beta / total_power if total_power > 0 else 0

        all_features.extend([
            relative_theta, relative_alpha, relative_beta, tbr
        ])

    return all_features


print("Feature extraction function created successfully!")


# Prepare ML dataset
X = []
y = []

for folder_name, label in folders.items():

    folder_path = BASE_DIR / folder_name

    for file_path in sorted(folder_path.rglob("*.mat")):

        features = extract_features(file_path)

        X.append(features)
        y.append(label)

# Convert lists to NumPy arrays
X = np.array(X)
y = np.array(y)

np.save(BASE_DIR / "X_rel.npy", X)
np.save(BASE_DIR / "y_labels.npy", y)       # <-- add here

print("Dataset prepared successfully!")
print("X shape:", X.shape)
print("y shape:", y.shape)
print("ADHD recordings:", np.sum(y == 1))
print("Control recordings:", np.sum(y == 0))


from sklearn.model_selection import train_test_split

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training samples:", X_train.shape)
print("Testing samples:", X_test.shape)


from sklearn.ensemble import RandomForestClassifier

# Create our Random Forest model

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=3,
    min_samples_leaf=5,
    random_state=42
)

# Train the model
model.fit(X_train, y_train)

print("NeuroFocus EEG model trained successfully!")



from sklearn.metrics import accuracy_score

# Predict labels for unseen test recordings
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)
print("Accuracy Percentage:", accuracy * 100, "%")


from sklearn.metrics import classification_report

print("\nNeuroFocus Classification Report:")

print(classification_report(
    y_test,
    y_pred,
    target_names=["Control", "ADHD"]
))


from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Display model predictions against actual labels
ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    display_labels=["Control", "ADHD"],
    cmap="Blues"
)

plt.title("NeuroFocus - EEG Confusion Matrix")
plt.show()


from sklearn.model_selection import StratifiedKFold, cross_val_score

# Create 5-fold cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Evaluate using only the training data
cv_scores = cross_val_score(
    model,
    X_train,
    y_train,
    cv=cv,
    scoring="accuracy"
)

print("Cross-validation scores:", cv_scores)
print("Mean CV accuracy:", cv_scores.mean() * 100, "%")
print("CV standard deviation:", cv_scores.std() * 100, "%")


# Check whether our model is overfitting
train_accuracy = model.score(X_train, y_train)
test_accuracy = model.score(X_test, y_test)

print("Training Accuracy:", train_accuracy * 100, "%")
print("Testing Accuracy:", test_accuracy * 100, "%")


# Check channel counts across all EEG recordings
channel_counts = set()

for folder_name in folders:
    folder_path = BASE_DIR / folder_name

    for file_path in folder_path.rglob("*.mat"):
        data = loadmat(file_path)
        keys = [k for k in data if not k.startswith("__")]
        eeg = data[keys[0]]

        channel_counts.add(eeg.shape[1])

print("Channel counts found:", channel_counts)


# Check the extracted feature matrix
print("Missing values (NaN):", np.isnan(X).sum())
print("Infinite values:", np.isinf(X).sum())
print("Minimum feature value:", np.min(X))
print("Maximum feature value:", np.max(X))


# Find the largest value in each feature column
feature_maximums = np.max(X, axis=0)

print("First 8 feature maximums:")
print(feature_maximums[:8])


# Find the largest feature value in the dataset
row, col = np.unravel_index(
    np.argmax(X),
    X.shape
)

channel_names = [
    "Fp1", "Fp2", "F3", "F4", "C3", "C4",
    "P3", "P4", "O1", "O2", "F7", "F8",
    "T7", "T8", "P7", "P8", "Fz", "Cz", "Pz"
]

feature_names = ["Theta", "Alpha", "Beta", "TBR"]

print("Recording index:", row)
print("Electrode:", channel_names[col // 4])
print("Feature:", feature_names[col % 4])
print("Maximum value:", X[row, col])
print("Group label:", y[row])


# Reconstruct the filename order used for X
file_paths = []

for folder_name in folders:
    folder_path = BASE_DIR / folder_name

    for file_path in sorted(folder_path.rglob("*.mat")):
        file_paths.append(file_path)

print("Recording with maximum value:")
print(file_paths[79].relative_to(BASE_DIR))


# P3 is channel index 6
# Beta is feature index 2 within each channel
p3_beta_index = 6 * 4 + 2

# Get P3 beta power for all recordings
p3_beta_values = X[:, p3_beta_index]

print("P3 Beta Median:", np.median(p3_beta_values))
print("P3 Beta Maximum:", np.max(p3_beta_values))
print("Maximum / Median Ratio:",
      np.max(p3_beta_values) / np.median(p3_beta_values))


# Investigate the recording with high P3 beta power
file_path_p3 = (
    Path(__file__).resolve().parent
    / "Control_part1"
    / "Control_part1"
    / "v49p.mat"
)

p3_data = loadmat(file_path_p3)

# Access the EEG array
p3_eeg = p3_data["v49p"]

# P3 is column index 6
p3_signal = p3_eeg[:, 6]

# Display first 5 seconds
samples = min(640, len(p3_signal))
time_p3 = np.arange(samples) / 128

plt.figure(figsize=(10, 4))
plt.plot(time_p3, p3_signal[:samples])

plt.title("P3 Raw EEG - Control v49p")
plt.xlabel("Time (seconds)")
plt.ylabel("Recorded Value (units unconfirmed)")
plt.grid(True)
plt.show()


# Compare P3 beta power within the Control group
control_p3_beta = X[y == 0, p3_beta_index]

print("Control P3 Beta Median:",
      np.median(control_p3_beta))

print("Control P3 Beta Maximum:",
      np.max(control_p3_beta))

print("Control P3 Beta 95th Percentile:",
      np.percentile(control_p3_beta, 95))


# Exploratory check for unusually high P3 beta power
threshold = 3 * np.median(p3_beta_values)

high_values = np.where(p3_beta_values > threshold)[0]

print("Exploratory threshold:", threshold)
print("Number above threshold:", len(high_values))
print("Recording indices:", high_values)

import joblib

joblib.dump(model, BASE_DIR / "neurofocus_eeg_model.pkl")

print("NeuroFocus EEG model saved successfully!")




