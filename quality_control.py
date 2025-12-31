# quality_control_project.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt

# ===== Synthetic Data Generation =====
np.random.seed(42)  # For reproducibility
n_samples = 500

temperature = np.random.normal(loc=50, scale=10, size=n_samples)
pressure = np.random.normal(loc=100, scale=20, size=n_samples)
speed = np.random.normal(loc=2500, scale=300, size=n_samples)

# Synthetic label rule
defect_probability = (
    0.2 * (temperature - 50) +
    0.1 * (pressure - 100) +
    0.3 * (speed - 2500)
)
defect_probability = 1 / (1 + np.exp(-defect_probability))
labels = (defect_probability > 0.5).astype(int)

data = pd.DataFrame({
    "Temperature": temperature,
    "Pressure": pressure,
    "Speed": speed,
    "Quality": labels
})

# ==== Optional: Save data to CSV ====
data.to_csv("quality_control_data.csv", index=False)

print("First 5 rows of data:")
print(data.head())
print("\nClass distribution:\n", data['Quality'].value_counts())
print("\nData summary stats:\n", data.describe())

# ===== Train-Test Split =====
X = data[["Temperature", "Pressure", "Speed"]]
y = data["Quality"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ===== Scaling =====
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ===== Train Logistic Regression =====
model = LogisticRegression()
model.fit(X_train_scaled, y_train)

# ===== Evaluation =====
y_pred = model.predict(X_test_scaled)
print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ===== Visualization =====
plt.figure(figsize=(8, 5))
plt.scatter(data["Temperature"], data["Speed"], c=data["Quality"], cmap="bwr", alpha=0.6)
plt.xlabel("Temperature")
plt.ylabel("Speed")
plt.title("Quality vs Temperature & Speed")
plt.colorbar(label="Quality")
plt.grid(True)
plt.show()
