from pathlib import Path
from scipy.io import loadmat

BASE_DIR = Path(__file__).resolve().parent

files = sorted((BASE_DIR / "Control_part1").rglob("*.mat"))[:5]

for f in files:
    data = loadmat(f)
    keys = [k for k in data if not k.startswith("__")]
    eeg = data[keys[0]]
    # print the file name, eeg.shape, and the length in seconds (samples / 128)
    print(f"File: {f.name}, Shape: {eeg.shape}, Length: {eeg.shape[0] / 128:.2f} seconds")