import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

root = Path(sys.argv[1])
json_path, = root.rglob("users_demographics.json")
people = json.loads(json_path.read_text(encoding="utf-8-sig"))

labels = {}
for person in people:
    child = str(person.get("user") or person.get("username")).strip()
    diagnosis = str(person.get("diagnosed", "")).strip().lower()
    if diagnosis in ("yes", "no"):
        labels[child] = int(diagnosis == "yes")

features = [
    f"{measure}Bloque{block}"
    for block in range(1, 5)
    for measure in ("velocidadTrabajo", "omision", "comision")
]

rows, targets, seen = [], [], set()
for path in sorted(root.rglob("*_GAME_DATA_*.csv")):
    if path.name.startswith("._") or "AttentionRobotsDesktop" not in path.parts:
        continue
    child = path.name.split("_GAME_DATA_", 1)[0]
    if child not in labels:
        continue
    if child in seen:
        raise ValueError(f"Multiple game files for {child}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        record, = csv.DictReader(stream)
    rows.append([float(record[name]) for name in features])
    targets.append(labels[child])
    seen.add(child)

X = np.asarray(rows)
y = np.asarray(targets)
if X.shape != (131, 12) or y.sum() != 86 or not np.isfinite(X).all():
    raise ValueError("Training data differs from the verified audit.")

print(f"Children: {len(y)} | Features: {X.shape[1]} | Yes: {y.sum()} | No: {(y == 0).sum()}")
folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))
models = {
    "Majority baseline": DummyClassifier(strategy="most_frequent"),
    "Behaviour logistic regression": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000)
    ),
}

for name, model in models.items():
    scores = cross_validate(
        model, X, y, cv=folds,
        scoring=["accuracy", "balanced_accuracy", "roc_auc"],
        error_score="raise",
    )
    print(f"\n{name} (mean +/- SD across 5 folds)")
    for metric in ("accuracy", "balanced_accuracy", "roc_auc"):
        values = scores[f"test_{metric}"]
        print(f"  {metric}: {values.mean():.3f} +/- {values.std(ddof=1):.3f}")
