# ============================================================
#   Train the Linear Regression Model & Save as Pickle
# ============================================================

import pandas as pd
import pickle
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import numpy as np

# ── Load Dataset ──────────────────────────────────────────
df = pd.read_csv("house_dataset.csv")

# ── Features & Target ─────────────────────────────────────
X = df[["Area_sqft", "Bedrooms", "Age_years"]]
y = df["Price"]

# ── Train / Test Split ────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── Train Model ───────────────────────────────────────────
model = LinearRegression(fit_intercept=True)
model.fit(X_train, y_train)

# ── Evaluate ──────────────────────────────────────────────
y_pred = model.predict(X_test)
mae  = mean_absolute_error(y_test, y_pred)
r2   = r2_score(y_test, y_pred)

print("✅ Model trained successfully!")
print(f"   MAE : ${mae:,.0f}")
print(f"   R²  : {r2:.4f} ({r2*100:.1f}%)")

# ── Save Model as Pickle ──────────────────────────────────
with open("house_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("\n💾 Model saved  →  house_model.pkl")
print("   Run 'python app.py' to start the API server.")
