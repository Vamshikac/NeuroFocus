import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

root = Path(r"C:\Users\Akashkumar Raju\Downloads\BALLADEER ADHD DATASET")
json_path, = root.rglob("users_demographics.json")
people = json.loads(json_path.read_text(encoding="utf-8-sig"))
labelled = {
    str(p.get("user") or p.get("username")).strip()
    for p in people
    if str(p.get("diagnosed", "")).strip().lower() in ("yes", "no")
}

channels = ["EEG." + name for name in
            "AF3 F7 F3 FC5 T7 P7 O1 O2 P8 T8 FC6 F4 F8 AF4".split()]
counts = Counter()
rates = {}

def number(value):
    try:
        return float(value)
    except (ValueError, TypeError):
        return np.nan

for game in root.rglob("*_GAME_DATA_*.csv"):
    if game.name.startswith("._") or "AttentionRobotsDesktop" not in game.parts:
        continue
    child = game.name.split("_GAME_DATA_", 1)[0]
    if child not in labelled:
        continue
    prefixes = (f"{child}_EPOC".casefold(), f"{child}_EEG_".casefold())
    for eeg in game.parent.glob("*.csv"):
        if not eeg.name.casefold().startswith(prefixes):
            continue
        with eeg.open(encoding="utf-8-sig", newline="") as stream:
            meta = stream.readline()
            hz = int(re.search(r"\beeg_(\d+)", meta, re.I).group(1))
            reader = csv.reader(stream)
            header = next(reader)
            cols = [header.index(name) for name in ["Timestamp", *channels]]
            rows = [
                [number(row[i]) if i < len(row) else np.nan for i in cols]
                for row in reader if row
            ]

        counts["Files checked"] += 1
        if len(rows) < 2:
            counts["Files with fewer than two samples"] += 1
            continue

        data = np.asarray(rows)
        signal = data[:, 1:]
        finite = np.isfinite(signal)
        counts["Files with missing or invalid EEG values"] += int(not finite.all())

        flat = False
        for values in signal.T:
            valid = values[np.isfinite(values)]
            if valid.size >= 2 and valid.min() == valid.max():
                flat = True
        counts["Files with a whole-session flat electrode"] += int(flat)

        times = data[:, 0]
        steps = np.diff(times)
        counts["Files with invalid timestamps"] += int(not np.isfinite(times).all())
        counts["Files with repeated or backward timestamps"] += int(np.any(steps <= 0))
        counts["Files with a gap over two sample intervals"] += int(np.any(steps > 2 / hz))
        positive = steps[np.isfinite(steps) & (steps > 0)]
        if positive.size:
            rates.setdefault(hz, []).append(1 / np.median(positive))

        if counts["Files checked"] % 20 == 0:
            print(f"Checked {counts['Files checked']} files...", flush=True)

print("\nEEG quality summary")
for key, value in counts.items():
    print(f"{key}: {value}")
for hz, observed in sorted(rates.items()):
    print(f"Header {hz} Hz | observed rates: {min(observed):.1f} to {max(observed):.1f} Hz")