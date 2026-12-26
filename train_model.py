
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load dataset
df = pd.read_csv("dataset/SolarPrediction.csv")

print("Original Dataset Shape:", df.shape)

# 2. Remove duplicate records
print("\nDuplicate Records:", df.duplicated().sum())

df = df.drop_duplicates()

# 3. Select required columns
features = [
    "Temperature",
    "Pressure",
    "Humidity",
    "WindDirection(Degrees)",
    "Speed"
]

target = "Radiation"

# 4. Convert selected columns into numeric format
for col in features + [target]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# 5. Remove rows with missing values
df = df.dropna(subset=features + [target])

print("\nCleaned Dataset Shape:", df.shape)

# 6. Display statistical information
print("\nStatistical Summary:")
print(df[features + [target]].describe())

# 7. Correlation heatmap
plt.figure(figsize=(10, 6))

sns.heatmap(
    df[features + [target]].corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Weather Features Correlation")
plt.tight_layout()
plt.savefig("correlation_heatmap.png")
plt.show()

# 8. Radiation distribution
plt.figure(figsize=(8, 5))

sns.histplot(df["Radiation"], kde=True)

plt.title("Solar Radiation Distribution")
plt.xlabel("Radiation (W/m²)")
plt.ylabel("Frequency")

plt.tight_layout()
plt.savefig("radiation_distribution.png")
plt.show()

# 9. Temperature vs Radiation
plt.figure(figsize=(8, 5))

plt.scatter(
    df["Temperature"],
    df["Radiation"],
    alpha=0.3
)

plt.title("Temperature vs Solar Radiation")
plt.xlabel("Temperature")
plt.ylabel("Radiation (W/m²)")

plt.tight_layout()
plt.savefig("temperature_radiation.png")
plt.show()

print("\nEDA COMPLETED SUCCESSFULLY!")



# ==========================================
# PHASE 5: MACHINE LEARNING MODEL TRAINING
# ==========================================

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
import joblib
import os

print("\nSTARTING MACHINE LEARNING...")

# 1. Sort records chronologically
df = df.sort_values("UNIXTime").reset_index(drop=True)

# 2. Select input features
features = [
    "Temperature",
    "Pressure",
    "Humidity",
    "WindDirection(Degrees)",
    "Speed"
]

target = "Radiation"

X = df[features]
y = df[target]

# 3. Split into training and testing data
split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# 4. Create Random Forest model
model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("regressor", RandomForestRegressor(
    n_estimators=30,
    max_depth=12,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
))
])

# 5. Train the model
print("\nTraining Random Forest Model...")

model.fit(X_train, y_train)

print("Training completed!")

# 6. Make predictions
y_pred = model.predict(X_test)

# 7. Evaluate the model
mae = mean_absolute_error(y_test, y_pred)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))

r2 = r2_score(y_test, y_pred)

print("\n========== MODEL PERFORMANCE ==========")

print("MAE:", round(mae, 2))

print("RMSE:", round(rmse, 2))

print("R2 Score:", round(r2, 4))

print("R2 Percentage:", round(r2 * 100, 2), "%")

# 8. Save the trained model
os.makedirs("model", exist_ok=True)

model_bundle = {
    "model": model,
    "features": features,
    "ranges": {
        col: (
            float(X[col].min()),
            float(X[col].max())
        )
        for col in features
    },
    "defaults": {
        col: float(X[col].median())
        for col in features
    },
    "metrics": {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(r2)
    }
}

joblib.dump(model_bundle, "model/solar_model.pkl", compress=3)

print("\nMODEL SAVED SUCCESSFULLY!")
print("File: model/solar_model.pkl")
