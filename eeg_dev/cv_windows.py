from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

BASE_DIR = Path(__file__).resolve().parent

X = np.load(BASE_DIR / "X_windows.npy")
y = np.load(BASE_DIR / "y_windows.npy")
groups = np.load(BASE_DIR / "groups_windows.npy")

window_accs = []
child_accs = []
child_aurocs = []

for seed in range(5):
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)

    for train_idx, test_idx in cv.split(X, y, groups):
        model = RandomForestClassifier(
            n_estimators=100, max_depth=3, min_samples_leaf=5, random_state=42
        )
        model.fit(X[train_idx], y[train_idx])

        # Probability of ADHD for every test window
        proba = model.predict_proba(X[test_idx])[:, 1]

        # Window-level accuracy
        pred = (proba >= 0.5).astype(int)
        window_accs.append(np.mean(pred == y[test_idx]))

        # Child-level accuracy
        test_groups = groups[test_idx]
        test_labels = y[test_idx]
        child_labels = []
        child_probabilities = []
        for g in np.unique(test_groups):
            mask = test_groups == g
            child_proba = proba[mask].mean()
            child_probabilities.append(child_proba)
            child_labels.append(test_labels[mask][0])

        child_predictions = (np.asarray(child_probabilities) >= 0.5).astype(int)
        child_accs.append(np.mean(child_predictions == np.asarray(child_labels)))
        if len(set(child_labels)) == 2:
            child_aurocs.append(roc_auc_score(child_labels, child_probabilities))

print(f"Window-level accuracy: {np.mean(window_accs) * 100:.1f}% ± {np.std(window_accs) * 100:.1f} pp")
print(f"Child-level accuracy: {np.mean(child_accs) * 100:.1f}% ± {np.std(child_accs) * 100:.1f} pp")
if child_aurocs:
    print(f"Child-level AUROC: {np.mean(child_aurocs):.3f} ± {np.std(child_aurocs):.3f} "
          f"(fold SD, {len(child_aurocs)}/{len(child_accs)} folds)")
else:
    print("Child-level AUROC unavailable because every test fold contains one class.")


