import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score


def compare_fusion(rows, quality_path=None):
    """Each row contains child_id, fold, label (0/1), gameplay P(yes), EEG P(yes)."""
    path = Path(quality_path) if quality_path else (
        Path.home() / "Downloads" / "balladeer_eeg_quality.csv"
    )

    coverage = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            child = row["child_id"].strip()
            if child in coverage:
                raise ValueError(f"Duplicate child_id in quality CSV: {child}")
            coverage[child] = float(row["usable_percent"])

    ids, folds, labels, game, eeg = zip(*rows)
    ids = [str(child).strip() for child in ids]
    if len(ids) != 113 or len(set(ids)) != 113 or set(ids) != set(coverage):
        raise ValueError("Expected the same 113 unique child IDs in scores and quality CSV.")

    folds = np.asarray(folds)
    y = np.asarray(labels)
    game = np.asarray(game, dtype=float)
    eeg = np.asarray(eeg, dtype=float)
    q = np.array([coverage[child] for child in ids])

    if set(y) != {0, 1} or y.sum() != 75 or len(np.unique(folds)) != 5:
        raise ValueError("Expected five folds with 75 yes and 38 no across all children.")
    if not np.all((q >= 0) & (q <= 100)):
        raise ValueError("usable_percent must be between 0 and 100 for every child.")
    for probs in (game, eeg):
        if not np.all((probs >= 0) & (probs <= 1)):
            raise ValueError("Expected P(yes) between 0 and 1 for every child.")

    eeg_weight = 0.5 * q / 100
    methods = {
        "50/50": (game + eeg) / 2,
        "Quality-guided": (1 - eeg_weight) * game + eeg_weight * eeg,
    }

    fixed = methods["50/50"]
    guided = methods["Quality-guided"]
        # Brier score is the mean squared distance from the true 0/1 label.
    fixed_brier = np.mean((fixed - y) ** 2)
    guided_brier = np.mean((guided - y) ** 2)
    print(f"\nBrier score across {len(y)} held-out children (lower is better)")
    print(f"50/50:          {fixed_brier:.6f}")
    print(f"Quality-guided: {guided_brier:.6f}")
    print(f"Paired change:  {guided_brier - fixed_brier:+.6f}")
    fixed_correct = (fixed >= 0.5) == y
    guided_correct = (guided >= 0.5) == y

    print("\nEffect of coverage weighting across all held-out children")
    print(f"Changed predicted label: {np.sum((fixed >= 0.5) != (guided >= 0.5))}")
    print(f"Changed from wrong to correct: {np.sum(~fixed_correct & guided_correct)}")
    print(f"Changed from correct to wrong: {np.sum(fixed_correct & ~guided_correct)}")

    print("\nFive children with the lowest EEG coverage")
    print("Child ID       Coverage   EEG wt   Game P   EEG P   50/50   Guided   True")
    for i in np.argsort(q)[:5]:
        print(f"{ids[i]:14} {q[i]:7.2f}% {eeg_weight[i]:7.3f} "
              f"{game[i]:8.3f} {eeg[i]:7.3f} {fixed[i]:7.3f} "
              f"{guided[i]:8.3f} {int(y[i]):6d}")

    results = {}
    for name, scores in methods.items():
        fold_metrics = []
        for fold in np.unique(folds):
            mask = folds == fold
            actual = y[mask]
            prob = scores[mask]
            if len(np.unique(actual)) != 2:
                raise ValueError(f"Fold {fold} needs both classes for AUROC.")
            pred = prob >= 0.5
            fold_metrics.append([
                accuracy_score(actual, pred),
                balanced_accuracy_score(actual, pred),
                roc_auc_score(actual, prob),
            ])
        results[name] = np.array(fold_metrics)

    results["Guided minus 50/50"] = results["Quality-guided"] - results["50/50"]
    print("\nFive-fold mean +/- sample SD")
    print(f"{'Method':20} {'Accuracy':20} {'Balanced accuracy':20} AUROC")
    for name, values in results.items():
        cells = [f"{col.mean():.4f} +/- {col.std(ddof=1):.4f}" for col in values.T]
        print(f"{name:20} " + "    ".join(cells))