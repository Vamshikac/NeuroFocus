"""Count BALLADEER Attention Robots CSVs and match them to participant metadata."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

GAME_FILENAME = re.compile(r"(.+)_GAME_DATA_(.+)\.csv", re.IGNORECASE)
DIAGNOSIS_VALUES = ("yes", "no", "undetermined")


def read_demographics(path):
    records = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(records, list) or not records:
        raise ValueError("Expected a non-empty list in users_demographics.json.")

    labels = {}
    for row_number, record in enumerate(records, 1):
        if not isinstance(record, dict):
            raise ValueError(f"Demographics record {row_number} must be an object.")
        # The paper documents 'username'; released data examples use 'user'.
        identifiers = {
            str(record[key]).strip()
            for key in ("user", "username")
            if record.get(key) is not None and str(record[key]).strip()
        }
        if len(identifiers) != 1:
            raise ValueError(f"Demographics record {row_number} has a missing or ambiguous ID.")
        participant_id = identifiers.pop()
        if participant_id in labels:
            raise ValueError(f"Demographics record {row_number} repeats a participant ID.")
        diagnosis = str(record.get("diagnosed") or "").strip().casefold()
        labels[participant_id] = diagnosis if diagnosis in DIAGNOSIS_VALUES else "missing or unexpected"
    return labels


def audit(root):
    if not root.is_dir():
        raise ValueError("Dataset folder does not exist.")

    csv_count = 0
    demographics_files = []
    files_per_child = Counter()
    for path in root.rglob("*"):
        if path.name.startswith("._"):
            continue
        name = path.name.casefold()
        if name == "users_demographics.json" and path.is_file():
            demographics_files.append(path)
        if path.suffix.casefold() != ".csv" or "_game_data" not in name:
            continue
        if not any(part.casefold() == "attentionrobotsdesktop" for part in path.parts[:-1]):
            continue
        if not path.is_file():
            continue
        csv_count += 1
        match = GAME_FILENAME.fullmatch(path.name)
        if match:
            files_per_child[match.group(1)] += 1

    print(f"Attention Robots GAME_DATA CSVs: {csv_count}", flush=True)
    print(f"CSVs with an unrecognized filename: {csv_count - sum(files_per_child.values())}", flush=True)
    if len(demographics_files) != 1:
        raise ValueError(
            f"Found {len(demographics_files)} copies of users_demographics.json. "
            "Pass the folder containing one extracted dataset."
        )

    labels = read_demographics(demographics_files[0])
    matched = files_per_child.keys() & labels.keys()
    unmatched = files_per_child.keys() - labels.keys()
    diagnosis_counts = Counter(labels[participant_id] for participant_id in matched)

    print(f"Participants in demographics: {len(labels)}")
    print(f"Unique participants in game filenames: {len(files_per_child)}")
    print(f"Participants with multiple game CSVs: {sum(n > 1 for n in files_per_child.values())}")
    print(f"Matched game CSVs: {sum(files_per_child[participant_id] for participant_id in matched)}")
    print(f"Matched participants: {len(matched)}")
    print(f"Game participants without demographics: {len(unmatched)}")
    print(f"Game CSVs with an ID absent from demographics: {sum(files_per_child[i] for i in unmatched)}")
    print(f"Demographics participants without a game CSV: {len(labels.keys() - files_per_child.keys())}")
    print("Diagnosis status among matched participants")
    for label in (*DIAGNOSIS_VALUES, "missing or unexpected"):
        print(f"  {label}: {diagnosis_counts[label]}")
    print(f"Matched participants with a yes/no label: {diagnosis_counts['yes'] + diagnosis_counts['no']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_folder", type=Path, help="Root of the extracted BALLADEER dataset")
    args = parser.parse_args()
    try:
        audit(args.dataset_folder)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
