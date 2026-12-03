import csv
import json
import re
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import welch

ROOT = Path.home() / "Downloads" / "BALLADEER ADHD DATASET"
OUTPUT = ROOT.parent / "balladeer_eeg_features.csv"

ELECTRODES = "AF3 F7 F3 FC5 T7 P7 O1 O2 P8 T8 FC6 F4 F8 AF4".split()
MEASURES = ["theta", "alpha", "beta", "theta_beta_ratio"]
FEATURE_NAMES = [
    f"{electrode}_{measure}"
    for electrode in ELECTRODES
    for measure in MEASURES
]


def extract_recording(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        metadata = stream.readline()
        rate = re.search(r"\beeg_(\d+)", metadata, re.I)
        if rate is None:
            raise ValueError(f"Missing EEG sampling rate in {path.name}")
        hz = int(rate.group(1))

        reader = csv.reader(stream)
        header = next(reader)
        columns = ["Timestamp"] + [f"EEG.{name}" for name in ELECTRODES]
        indices = [header.index(name) for name in columns]
        data = np.array([
            [float(row[i]) for i in indices]
            for row in reader if row
        ])

    if data.size == 0:
        return hz, 0, None
    if not np.isfinite(data).all():
        raise ValueError(f"Unexpected missing or invalid value in {path.name}")

    steps = np.diff(data[:, 0])
    if np.any(steps <= 0):
        raise ValueError(f"Timestamps out of order in {path.name}")

    # The sample after a gap starts a new continuous stretch.
    cuts = np.flatnonzero(steps > 2 / hz) + 1
    window_size = 4 * hz
    windows = []

    for stretch in np.split(data[:, 1:], cuts):
        for start in range(0, len(stretch) - window_size + 1, window_size):
            window = stretch[start:start + window_size]
            if np.any(np.ptp(window, axis=0) == 0):
                continue

            frequencies, psd = welch(
                window, fs=hz, window="hann", nperseg=2 * hz,
                noverlap=hz, detrend="constant", axis=0,
            )

            powers = []
            for low, high in [(4, 8), (8, 13), (13, 30)]:
                band = (frequencies >= low) & (frequencies <= high)
                power = trapezoid(psd[band], x=frequencies[band], axis=0)
                powers.append(power)

            theta, alpha, beta = powers
            if np.any(beta <= 0):
                continue
            features = np.column_stack([theta, alpha, beta, theta / beta])
            if np.isfinite(features).all():
                windows.append(features.ravel())

    if not windows:
        return hz, 0, None
    return hz, len(windows), np.median(windows, axis=0)


def main():
    if not ROOT.is_dir():
        raise SystemExit(f"Dataset folder not found: {ROOT}")

    json_path, = ROOT.rglob("users_demographics.json")
    people = json.loads(json_path.read_text(encoding="utf-8-sig"))
    labels = {}
    for person in people:
        child = str(person.get("user") or person.get("username")).strip()
        label = str(person.get("diagnosed", "")).strip().lower()
        if label in ("yes", "no"):
            labels[child] = label

    rows = []
    matched = set()
    for game in sorted(ROOT.rglob("*_GAME_DATA_*.csv")):
        if game.name.startswith("._") or "AttentionRobotsDesktop" not in game.parts:
            continue
        child = game.name.split("_GAME_DATA_", 1)[0]
        if child not in labels:
            continue

        prefixes = (f"{child}_EPOC".casefold(), f"{child}_EEG_".casefold())
        files = [
            p for p in game.parent.glob("*.csv")
            if p.name.casefold().startswith(prefixes)
        ]
        if not files:
            continue
        if len(files) != 1 or child in matched:
            raise ValueError(f"Ambiguous EEG match for {child}")

        matched.add(child)
        hz, count, features = extract_recording(files[0])
        if features is not None:
            rows.append([child, labels[child], hz, count, *features])

        if len(matched) % 20 == 0:
            print(f"Processed {len(matched)} recordings...", flush=True)

    if not rows:
        raise SystemExit("No usable EEG windows found. Check the dataset path and files.")

    header = ["child_id", "diagnosed", "sampling_hz", "valid_windows", *FEATURE_NAMES]
    temporary = OUTPUT.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
    temporary.replace(OUTPUT)

    print(f"Matched EEG recordings: {len(matched)}")
    print(f"Children with usable windows: {len(rows)}")
    print(f"Children with zero usable windows: {len(matched) - len(rows)}")
    print(f"EEG feature matrix shape: ({len(rows)}, {len(FEATURE_NAMES)})")
    print(f"Saved to: {OUTPUT}")


if __name__ == "__main__":
    main()