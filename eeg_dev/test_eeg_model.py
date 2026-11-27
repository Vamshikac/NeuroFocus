
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Load our trained model
model_path = BASE_DIR / "neurofocus_eeg_model.pkl"

model = joblib.load(model_path)

print("NeuroFocus EEG model loaded successfully!")
print("Model type:", type(model).__name__)
print("Expected features:", model.n_features_in_)
