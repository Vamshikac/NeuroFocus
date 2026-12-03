import csv

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from extract_eeg_features import FEATURE_NAMES, OUTPUT, ROOT


# Each EEG row belongs to one child.
with OUTPUT.open(encoding="utf-8-sig", newline="") as stream:
    eeg_rows = list(csv.DictReader(stream))

ids = [row["child_id"] for row in eeg_rows]
if len(ids) != 113 or len(set(ids)) != 113:
    raise ValueError("Expected exactly 113 unique children in the EEG CSV.")

label_codes = {"yes": 1, "no": 0}
y = np.array([label_codes[row["diagnosed"]] for row in eeg_rows])
eeg = np.array([[float(row[name]) for name in FEATURE_NAMES] for row in eeg_rows])

# Match gameplay by child ID, so both matrices have the same row order.
game_features = [
    f"{measure}Bloque{block}"
    for block in range(1, 5)
    for measure in ("velocidadTrabajo", "omision", "comision")
]
wanted = set(ids)
game_by_id = {}

for path in ROOT.rglob("*_GAME_DATA_*.csv"):
    if path.name.startswith("._") or "AttentionRobotsDesktop" not in path.parts:
        continue
    child = path.name.split("_GAME_DATA_", 1)[0]
    if child not in wanted:
        continue
    if child in game_by_id:
        raise ValueError(f"Duplicate gameplay file for {child}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        record, = csv.DictReader(stream)
    game_by_id[child] = [float(record[name]) for name in game_features]

if wanted != set(game_by_id):
    raise ValueError(f"Missing gameplay for {len(wanted - set(game_by_id))} children.")

game = np.array([game_by_id[child] for child in ids])
combined = np.column_stack([game, eeg])
if not np.isfinite(combined).all():
    raise ValueError("The matched feature table contains a missing or infinite value.")

# Create the splits once and reuse them for every model.
folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(game, y))
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
experiments = [
    ("Majority baseline", DummyClassifier(strategy="most_frequent"), game),
    ("Gameplay only", model, game),
    ("EEG only", model, eeg),
    ("Gameplay + EEG", model, combined),
]

print(f"Matched children: {len(y)} | yes: {y.sum()} | no: {(y == 0).sum()}")
print("Results are means +/- SD across the same five folds.")
from quality_fusion import compare_fusion

held_out = {}

for name, estimator, features in experiments:
    need_predictions = name in ("Gameplay only", "EEG only")
    scores = cross_validate(
        estimator, features, y, cv=folds,
        scoring=["accuracy", "balanced_accuracy", "roc_auc"],
        return_estimator=need_predictions,
        error_score="raise",
    )

    print(f"\n{name}")
    for metric in ("accuracy", "balanced_accuracy", "roc_auc"):
        values = scores[f"test_{metric}"]
        print(f"  {metric}: {values.mean():.3f} +/- {values.std(ddof=1):.3f}")

    if need_predictions:
        probabilities = np.full(len(y), np.nan)
        for fitted, (_, test_idx) in zip(scores["estimator"], folds, strict=True):
            yes_col = list(fitted.classes_).index(1)
            probabilities[test_idx] = fitted.predict_proba(features[test_idx])[:, yes_col]
        held_out[name] = probabilities

fusion_rows = []
for fold_number, (_, test_idx) in enumerate(folds, start=1):
    for i in test_idx:
        fusion_rows.append((
            ids[i],
            fold_number,
            y[i],
            held_out["Gameplay only"][i],
            held_out["EEG only"][i],
        ))

compare_fusion(fusion_rows)