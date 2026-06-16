import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import pickle
import os

# ── 1. Load data ──────────────────────────────────────────────
df = pd.read_csv("data/city_day.csv")
print(f"Raw data: {df.shape}")

# ── 2. Clean ──────────────────────────────────────────────────
df["Date"] = pd.to_datetime(df["Date"])
df = df.dropna(subset=["AQI"])          # drop rows with no AQI label
df = df[df["AQI"] > 0]                  # remove zero/invalid AQI

# Fill missing pollutant values with city median
pollutants = ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3", "Benzene", "Toluene", "Xylene"]
for col in pollutants:
    df[col] = df.groupby("City")[col].transform(lambda x: x.fillna(x.median()))

df = df.dropna()   # drop any remaining nulls
print(f"After cleaning: {df.shape}")

# ── 3. Feature engineering ────────────────────────────────────
df["year"]      = df["Date"].dt.year
df["month"]     = df["Date"].dt.month
df["day"]       = df["Date"].dt.day
df["dayofweek"] = df["Date"].dt.dayofweek
df["quarter"]   = df["Date"].dt.quarter

# Encode city as a number
le = LabelEncoder()
df["city_enc"] = le.fit_transform(df["City"])

# Save label encoder for the dashboard later
os.makedirs("models", exist_ok=True)
with open("models/city_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

# ── 4. Define features & target ───────────────────────────────
FEATURES = pollutants + ["year", "month", "day", "dayofweek", "quarter", "city_enc"]
TARGET   = "AQI"

X = df[FEATURES]
y = df[TARGET]

# ── 5. Train / test split ─────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Train: {X_train.shape} | Test: {X_test.shape}")

# ── 6. Train XGBoost model ────────────────────────────────────
print("\nTraining XGBoost model...")
model = xgb.XGBRegressor(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    verbosity=0,
)
model.fit(X_train, y_train)

# ── 7. Evaluate ───────────────────────────────────────────────
preds = model.predict(X_test)
mae   = mean_absolute_error(y_test, preds)
rmse  = np.sqrt(mean_squared_error(y_test, preds))
r2    = r2_score(y_test, preds)

print(f"\nModel Performance:")
print(f"  MAE  : {mae:.2f}")
print(f"  RMSE : {rmse:.2f}")
print(f"  R²   : {r2:.4f}")

# ── 8. Save model ─────────────────────────────────────────────
with open("models/xgb_aqi_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("models/feature_names.pkl", "wb") as f:
    pickle.dump(FEATURES, f)

print("\nModel saved to models/xgb_aqi_model.pkl")