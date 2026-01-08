# -------------------------
# 1️⃣ Import Libraries
# -------------------------
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import os

# -------------------------
# 2️⃣ Load Dataset (VS Code / lokal)
# -------------------------
file_name = "project_risk_raw_dataset.csv"  # vendos path-in e saktë

if os.path.exists(file_name):
    print(f"✔ Loading dataset from local file: {file_name}")
    df = pd.read_csv(file_name)
else:
    raise FileNotFoundError(f"File not found: {file_name}. Kontrollo path-in!")

print("Shape of dataset:", df.shape)
print(df.head())

# -------------------------
# 3️⃣ Handle Missing Values
# -------------------------
numerical_cols = df.select_dtypes(include=['float64', 'int64']).columns
categorical_cols = df.select_dtypes(include=['object']).columns

# Fill missing numerical values with median
df[numerical_cols] = df[numerical_cols].fillna(df[numerical_cols].median())

# Fill missing categorical values with mode
for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# -------------------------
# 4️⃣ Drop unneeded columns & prepare categorical list
# -------------------------
if 'Project_ID' in df.columns:
    df = df.drop(['Project_ID'], axis=1)  # drop identifier
target = 'Risk_Level'

# Update categorical columns list to exclude target & removed columns
categorical_cols = [col for col in categorical_cols if col != target and col != 'Project_ID']

# -------------------------
# 5️⃣ Encode Categorical Columns
# -------------------------
df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

# -------------------------
# 6️⃣ Scale Numerical Features (Optional)
# -------------------------
scaler = StandardScaler()
df[numerical_cols] = scaler.fit_transform(df[numerical_cols])

# -------------------------
# 7️⃣ Split Features and Target
# -------------------------
X = df.drop(target, axis=1)
y = df[target]

# -------------------------
# 8️⃣ Train-Test Split
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("✅ Prepared dataset ready for training!")
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("Target distribution in train:\n", y_train.value_counts())
