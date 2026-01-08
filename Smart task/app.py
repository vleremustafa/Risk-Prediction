import streamlit as st
import sqlite3
import hashlib
import json
import requests
import pandas as pd

# -------------------------
# SQLite setup
# -------------------------
conn = sqlite3.connect("project_risk.db", check_same_thread=False)
c = conn.cursor()

# Users table
c.execute("""
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    password TEXT NOT NULL
)
""")

# Projects table
c.execute("""
CREATE TABLE IF NOT EXISTS projects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    team_size INTEGER,
    budget REAL,
    timeline INTEGER,
    complexity REAL,
    stakeholders INTEGER,
    predicted_risk TEXT,
    probability_json TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id)
)
""")
conn.commit()

# -------------------------
# Password hashing / login functions
# -------------------------
def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def register_user(username, password):
    try:
        c.execute("INSERT INTO users (username, password) VALUES (?, ?)",
                  (username, hash_password(password)))
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False

def login_user(username, password):
    c.execute("SELECT id, password FROM users WHERE username = ?", (username,))
    row = c.fetchone()
    if row and row[1] == hash_password(password):
        return row[0]
    return None

def save_project(user_id, project_name, team_size, budget, timeline, complexity, stakeholders, predicted_risk, probabilities):
    c.execute("""
        INSERT INTO projects 
        (user_id, project_name, team_size, budget, timeline, complexity, stakeholders, predicted_risk, probability_json)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        user_id, project_name, team_size, budget, timeline, complexity, stakeholders,
        predicted_risk, json.dumps(probabilities)
    ))
    conn.commit()


def get_user_projects(user_id):
    c.execute("SELECT * FROM projects WHERE user_id = ? ORDER BY created_at DESC", (user_id,))
    return c.fetchall()

# -------------------------
# Streamlit Session State
# -------------------------
if 'user_id' not in st.session_state:
    st.session_state.user_id = None
if 'username' not in st.session_state:
    st.session_state.username = None
if 'show_main' not in st.session_state:
    st.session_state.show_main = False  # Controls main page visibility

# -------------------------
# Sidebar: Login/Register or Logout
# -------------------------
with st.sidebar:
    st.title("🔒 Authentication")

    if st.session_state.user_id:
        st.write(f"✅ Logged in as **{st.session_state.username}**")
        if st.button("Logout"):
            st.session_state.user_id = None
            st.session_state.username = None
            st.session_state.show_main = False
    else:
        auth_choice = st.radio("Select:", ["Login", "Register"])
        username_input = st.text_input("Username")
        password_input = st.text_input("Password", type="password")

        if st.button("Submit"):
            if auth_choice == "Register":
                if register_user(username_input, password_input):
                    st.success("User registered! You can now login.")
                else:
                    st.error("Username already exists!")
            else:  # Login
                user_id = login_user(username_input, password_input)
                if user_id:
                    st.session_state.user_id = user_id
                    st.session_state.username = username_input
                    st.session_state.show_main = True
                    st.success(f"Logged in as {username_input}")
                else:
                    st.error("Invalid username or password")

# -------------------------
# Main Page: Prediction & History
# -------------------------
if st.session_state.user_id and st.session_state.show_main:
    st.header("📊 Project Risk Prediction")
    st.write("Enter your project details below:")

    # Project inputs
    project_name = st.text_input("Project Name", value="My Project")
    team_size = st.number_input("Team Size", min_value=1, max_value=1000, value=10)
    budget = st.number_input("Project Budget (USD)", min_value=0.0, value=50000.0)
    timeline = st.number_input("Estimated Timeline (Months)", min_value=1, max_value=120, value=6)
    complexity = st.slider("Complexity Score (1-10)", min_value=1.0, max_value=10.0, value=5.0)
    stakeholders = st.number_input("Number of Stakeholders", min_value=1, max_value=50, value=5)

    if st.button("Predict Risk"):
        payload = {
            "Project Name":project_name,
            "Team_Size": team_size,
            "Project_Budget_USD": budget,
            "Estimated_Timeline_Months": timeline,
            "Complexity_Score": complexity,
            "Stakeholder_Count": stakeholders
        }

        try:
            response = requests.post("http://127.0.0.1:8000/predict", json=payload)
            if response.status_code == 200:
                result = response.json()
                st.subheader("Predicted Risk Level:")
                st.success(result["predicted_risk"])

                st.subheader("Probability per class:")
                probs_df = pd.DataFrame.from_dict(result["probabilities"], orient='index', columns=['Probability'])
                st.bar_chart(probs_df)

                # Save project
                save_project(
                    st.session_state.user_id,
                    project_name,
                    team_size, budget, timeline, complexity, stakeholders,
                    result["predicted_risk"], result["probabilities"]
                )
            else:
                st.error("Error predicting risk. Check FastAPI server.")
        except requests.exceptions.RequestException as e:
            st.error(f"Failed to connect to FastAPI server: {e}")

    # -------------------------
    # User project history
    # -------------------------
    st.subheader("📁 Your Project History")
    projects = get_user_projects(st.session_state.user_id)
    if projects:
        for proj in projects:
            with st.expander(f"Project Name: {proj[10]} - Predicted Risk: {proj[7]}"):
                st.write(f"Team: {proj[2]}, Budget: ${proj[3]}, Timeline: {proj[4]} months")
                st.write(f"Complexity: {proj[5]}, Stakeholders: {proj[6]}")
                st.write("Probabilities:", json.loads(proj[8]))
    else:
        st.info("No projects yet. Predict a new project to see it here!")
