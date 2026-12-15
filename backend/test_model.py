import joblib
import xgboost as xgb
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

# Load XGBoost model
model = xgb.XGBRegressor()
model.load_model(MODEL_DIR / "xgboost_model.json")

# Load supporting files
features = joblib.load(MODEL_DIR / "feature_columns.pkl")
config = joblib.load(MODEL_DIR / "inventory_config.pkl")

print("MODEL LOADED:", type(model).__name__)
print("FEATURE COUNT:", len(features))
print("FEATURES:", features)
print("INVENTORY CONFIG:", config)