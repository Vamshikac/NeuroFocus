"""Measure timing gaps and usable EEG coverage in matched BALLADEER sessions."""
import csv
from pathlib import Path
from statistics import median

import numpy as np

from extract_eeg_features import ROOT, OUTPUT


def timing(path, hz, windows):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        stream.readline()
        reader = csv.reader(stream)
        index = next(reader).index("Timestamp")
        times = np.fromiter((float(row[index]) for row in reader if row), dtype=float)
    steps = np.diff(times)
    if not steps.size or not np.isfinite(times).all() or np.any(steps <= 0):
        raise ValueError(f"Invalid timestamp sequence in {path.name}")
    period = 1 / hz
    gaps = steps[steps > 2 * period]
    lost = float((gaps - period).sum())
    duration = float(times[-1] - times[0] + period)
    # Nominal sample time avoids timestamp jitter producing coverage above 100%.
    expected_samples = len(times) + lost * hz
    coverage = 100 * windows * 4 * hz / expected_samples
    if not 0 < coverage <= 100:
        raise ValueError(f"Window count disagrees with recording in {path.name}")
    return len(gaps), lost, duration, coverage


def main():
    with OUTPUT.open(encoding="utf-8-sig", newline="") as stream:
        features = list(csv.DictReader(stream))
    children = {row["child_id"]: row for row in features}
    if not children or len(children) != len(features):
        raise ValueError("Expected one feature row per child.")
    results = {}
    for game in ROOT.rglob("*_GAME_DATA_*.csv"):
        if game.name.startswith("._") or "AttentionRobotsDesktop" not in game.parts:
            continue
        child = game.name.split("_GAME_DATA_", 1)[0]
        if child not in children:
            continue
        if child in results:
            raise ValueError(f"Duplicate game session for {child}")
        prefixes = (f"{child}_EPOC".casefold(), f"{child}_EEG_".casefold())
        eeg, = [p for p in game.parent.glob("*.csv") if p.name.casefold().startswith(prefixes)]
        record = children[child]
        hz, windows = int(record["sampling_hz"]), int(record["valid_windows"])
        gaps, lost, duration, coverage = timing(eeg, hz, windows)
        results[child] = dict(child_id=child, sampling_hz=hz, valid_windows=windows,
                              gap_count=gaps, estimated_gap_seconds=lost,
                              elapsed_seconds=duration, usable_percent=coverage)
        if len(results) % 20 == 0:
            print(f"Checked {len(results)} recordings", flush=True)
    if results.keys() != children.keys():
        raise ValueError("Some feature rows could not be matched to recordings.")
    rows = list(results.values())
    dest = OUTPUT.with_name("balladeer_eeg_quality.csv")
    temp = dest.with_suffix(".csv.tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(dest)
    coverage = [r["usable_percent"] for r in rows]
    loss = [r["estimated_gap_seconds"] for r in rows if r["gap_count"]]
    print(f"Children: {len(rows)} | With timing gaps: {len(loss)}")
    if loss:
        print(f"Estimated gap seconds among affected recordings (median / max): {median(loss):.3f} / {max(loss):.3f}")
    print(f"Usable coverage, min / median / max (%): {min(coverage):.2f} / {median(coverage):.2f} / {max(coverage):.2f}")
    print(f"Saved to: {dest}")


if __name__ == "__main__":
    main()
