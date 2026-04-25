import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# Load data
df = pd.read_excel("data/m-score-data.xlsx")

# Clean columns
df.columns = df.columns.str.strip()
df.columns = df.columns.str.replace(' ', '_')
df.columns = df.columns.str.replace('-', '_')

# Create target
df['fraud'] = (df['M_score'] > -2.22).astype(int)

# Drop unnecessary columns
features = ['DSRI', 'GMI', 'AQI', 'SGI', 'DEPI', 'SGAI', 'TATA', 'LVGI']
df_model = df[features + ['fraud']]

# Features & target
X = df_model.drop(columns=['fraud'])
y = df_model['fraud']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
model = LogisticRegression()
model.fit(X_train_scaled, y_train)

# Evaluate
y_prob = model.predict_proba(X_test_scaled)[:, 1]
roc = roc_auc_score(y_test, y_prob)

print(f"ROC-AUC: {roc:.4f}")

# Save model & scaler
joblib.dump(model, "models/model.pkl")
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(X_train_scaled, "models/background.pkl")

print("Model and scaler saved successfully!")