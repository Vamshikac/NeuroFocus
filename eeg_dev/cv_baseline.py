from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score

BASE_DIR = Path(__file__).resolve().parent

# 1. Load the saved data (hint: np.load)
X = np.load(BASE_DIR / "X_rel.npy")
y = np.load(BASE_DIR / "y_labels.npy")

# 2. Same model as before
model = RandomForestClassifier(
    n_estimators=100, max_depth=3, min_samples_leaf=5, random_state=42
)

# 3. Repeated CV: 5 folds, repeated 10 times
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)

# 4. Run it on ALL of X and y (not X_train)
scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")

# 5. Print mean and std in percent
print(f"Mean accuracy: {scores.mean() * 100:.2f}%")
print(f"Std accuracy: {scores.std() * 100:.2f}%")