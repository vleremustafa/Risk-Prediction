# predict.py
import pandas as pd
import joblib
import os

# -------------------------
# 1️⃣ Load trained model
# -------------------------
model_path = "trained_model/random_forest_risk_model.pkl"
if not os.path.exists(model_path):
    raise FileNotFoundError(f"{model_path} not found. Run train.py first.")

rf_model = joblib.load(model_path)

# -------------------------
# 2️⃣ Function to prepare minimal input
# -------------------------
def prepare_input_minimal(user_input, X_train_columns):
    """
    Prepare user input for RandomForest prediction:
    - Adds default values for missing features
    - One-hot encodes categorical variables
    - Ensures all train columns are present
    """
    df = pd.DataFrame([user_input])

    # Default categorical values
    default_values = {
        "Change_Control_Maturity": "Basic",
        "Client_Experience_Level": "First-time",
        "Contract_Type": "Fixed",
        "Data_Security_Requirements": "Low",
        "Documentation_Quality": "Good",
        "Risk_Management_Maturity": "Basic",
        "Team_Colocation": "Fully Colocated",
        "Industry_Volatility": "Moderate"
    }

    for k, v in default_values.items():
        if k not in df.columns:
            df[k] = v

    # List of categorical columns
    categorical_cols = list(default_values.keys())
    
    # One-hot encode categorical
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

    # Add missing columns as 0
    for col in X_train_columns:
        if col not in df.columns:
            df[col] = 0

    # Reorder columns
    df = df[X_train_columns]

    return df

# -------------------------
# 3️⃣ Function to interactively get minimal input
# -------------------------
def get_minimal_project_input():
    project = {}
    print("Fut vetëm vlerat kryesore për projektin:")
    project["Team_Size"] = int(input("Team Size: "))
    project["Project_Budget_USD"] = float(input("Project Budget (USD): "))
    project["Estimated_Timeline_Months"] = int(input("Estimated Timeline (Months): "))
    project["Complexity_Score"] = float(input("Complexity Score (1-10): "))
    project["Stakeholder_Count"] = int(input("Number of Stakeholders: "))
    return project

# -------------------------
# 4️⃣ Run prediction
# -------------------------
user_input = get_minimal_project_input()
input_data = prepare_input_minimal(user_input, rf_model.feature_names_in_)

pred_class = rf_model.predict(input_data)[0]
pred_proba = rf_model.predict_proba(input_data)[0]

print("\n--- Predicted Project Risk ---")
print("Risk Level:", pred_class)
print("Probability per class:")
for cls, prob in zip(rf_model.classes_, pred_proba):
    print(f"{cls}: {prob*100:.1f}%")
