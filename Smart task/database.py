import sqlite3

# Krijo ose lidhu me DB
conn = sqlite3.connect("project_risk.db")
c = conn.cursor()

# Tabela për përdoruesit
c.execute("""
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    password TEXT NOT NULL
)
""")

# Tabela për projektet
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
conn.close()
