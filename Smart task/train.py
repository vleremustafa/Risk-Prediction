# -------------------------
# train.py - Complete Pipeline
# -------------------------
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# 1️⃣ Load dataset
file_name = "project_risk_raw_dataset.csv"
if os.path.exists(file_name):
    df = pd.read_csv(file_name)
else:
    raise FileNotFoundError(f"{file_name} not found.")

# 2️⃣ Handle missing values
numerical_cols = df.select_dtypes(include=['float64', 'int64']).columns
categorical_cols = df.select_dtypes(include=['object']).columns

df[numerical_cols] = df[numerical_cols].fillna(df[numerical_cols].median())
for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# 3️⃣ Drop unneeded columns
if 'Project_ID' in df.columns:
    df = df.drop(['Project_ID'], axis=1)
target = 'Risk_Level'

categorical_cols = [col for col in categorical_cols if col != target and col != 'Project_ID']

# 4️⃣ Encode categorical
df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

# 5️⃣ Scale numerical (optional)
scaler = StandardScaler()
df[numerical_cols] = scaler.fit_transform(df[numerical_cols])

# 6️⃣ Split X and y
X = df.drop(target, axis=1)
y = df[target]

# 7️⃣ Train-Test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 8️⃣ Train Random Forest
rf_model = RandomForestClassifier(
    n_estimators=10000,
    max_depth=None,
    class_weight='balanced',
    n_jobs=-1
)
rf_model.fit(X_train, y_train)
print(y.value_counts())
print("✅ Random Forest model trained!")

# 9️⃣ Save model
folder_name = "trained_model"
if not os.path.exists(folder_name):
    os.makedirs(folder_name)

model_filename = os.path.join(folder_name, "random_forest_risk_model.pkl")
joblib.dump(rf_model, model_filename)
print(f"✔ Model saved to {model_filename}")

# 10️⃣ Optional: Test accuracy
test_score = rf_model.score(X_test, y_test)
print(f"Test Accuracy: {test_score*100:.2f}%")
