
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt, welch
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np





# Locate the EEG recording
file_path = Path(__file__).resolve().parent / "ADHD_part1" / "v1p.mat"

# Read the MATLAB file
data = loadmat(file_path)

# Display the variables stored in it
print("Keys inside the MAT file:")
print(data.keys())

eeg = data['v1p']

print("EEG shape:", eeg.shape)

print("First 5 EEG samples:\n", eeg[:5])

print("EEG data type:", eeg.dtype)

# Select the first EEG channel
channel_1 = eeg[:, 0]

# Plot the signal
import numpy as np

sampling_rate = 128

time = np.arange(640) / sampling_rate

plt.plot(time, channel_1[:640])
plt.title("EEG Signal - Fp1 (Frontal Electrode)")
plt.xlabel("Time (seconds)")
plt.ylabel("Recorded Value (units unconfirmed)")
plt.show()


# Calculate FFT for the first 5 seconds of Fp1
signal = channel_1[:640].astype(float)

# Remove the average value
signal = signal - np.mean(signal)

print("Mean after removal:", np.mean(signal))

fft_values = np.fft.rfft(signal)
frequencies = np.fft.rfftfreq(len(signal), d=1/128)

print("FFT calculated successfully!")
print("Number of frequency bins:", len(frequencies))


# Calculate FFT magnitude
magnitude = np.abs(fft_values)

# Plot frequency spectrum
plt.figure(figsize=(10, 4))
plt.plot(frequencies, magnitude)

plt.title("EEG Frequency Spectrum - Fp1")
plt.xlabel("Frequency (Hz)")
plt.ylabel("FFT Magnitude")

plt.xlim(0, 40)
plt.grid(True)
plt.show()


# Design a Butterworth band-pass filter
sos = butter(
    4,
    [1, 40],
    btype="bandpass",
    fs=128,
    output="sos"
)

print("Band-pass filter designed successfully!")


# Apply the filter to the entire Fp1 recording
filtered_signal = sosfiltfilt(sos, channel_1.astype(float))

print("EEG filtering completed!")
print("Filtered signal shape:", filtered_signal.shape)


# Compare the first 5 seconds of raw and filtered EEG
time = np.arange(640) / 128

plt.figure(figsize=(12, 6))

plt.plot(time, channel_1[:640], label="Raw EEG", alpha=0.5)

plt.plot(time, filtered_signal[:640],
         label="Filtered EEG", linewidth=1.5)

plt.title("Raw vs Filtered EEG - Fp1")
plt.xlabel("Time (seconds)")
plt.ylabel("Recorded Value (units unconfirmed)")
plt.legend()
plt.grid(True)

plt.show()


# Save the filtered EEG signal
output_path = Path(__file__).resolve().parent / "filtered_fp1.npy"

np.save(output_path, filtered_signal)

print("Filtered EEG saved successfully!")


# Estimate power spectral density using Welch's method
frequencies_psd, psd = welch(
    filtered_signal,
    fs=128,
    nperseg=256
)

print("PSD calculated successfully!")
print("Number of PSD frequency bins:", len(frequencies_psd))


# Select frequencies in the alpha band (8–13 Hz)
alpha_mask = (frequencies_psd >= 8) & (frequencies_psd < 13)

# Calculate alpha band power
alpha_power = np.trapz(
    psd[alpha_mask],
    frequencies_psd[alpha_mask]
)

print("Alpha Band Power:", alpha_power)


# Select theta frequencies (4–8 Hz)
theta_mask = (frequencies_psd >= 4) & (frequencies_psd < 8)

# Calculate theta band power
theta_power = np.trapz(
    psd[theta_mask],
    frequencies_psd[theta_mask]
)

print("Theta Band Power:", theta_power)


# Select beta frequencies (13–30 Hz)
beta_mask = (frequencies_psd >= 13) & (frequencies_psd < 30)

# Calculate beta band power
beta_power = np.trapz(
    psd[beta_mask],
    frequencies_psd[beta_mask]
)

print("Beta Band Power:", beta_power)


# Calculate Theta/Beta Ratio
theta_beta_ratio = theta_power / beta_power

print("Theta/Beta Ratio:", theta_beta_ratio)


# Combine our EEG features into one array
features = np.array([
    theta_power,
    alpha_power,
    beta_power,
    theta_beta_ratio
])

print("EEG Feature Vector:", features)
print("Feature Vector Shape:", features.shape)


# Known group label from the dataset
# 1 = ADHD group, 0 = Control group
label = 1

print("EEG Features:", features)
print("Group Label:", label)





