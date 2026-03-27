import pandas as pd
import numpy as np
import os
import joblib
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

# --- 1. Fix Path Handling ---
# This ensures files are saved in C:\shivamani\flask\ (where app.py looks for them)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# --- 2. Fix Probability Sum Error ---
np.random.seed(42)
probs = np.array([0.006, 0.033, 0.426, 0.399, 0.124, 0.012]) # Adjusted to sum to 1.0 exactly
qualities = np.random.choice([3, 4, 5, 6, 7, 8], size=1599, p=probs)

# --- 3. Synthesize Data ---
records = []
for q in qualities:
    b = q / 8.0
    records.append({
        'fixed_acidity':        np.clip(np.random.normal(7.5+b*1.5, 1.5), 4, 16),
        'volatile_acidity':     np.clip(np.random.normal(0.75-b*0.3, 0.15), 0.12, 1.58),
        'citric_acid':          np.clip(np.random.normal(0.1+b*0.35, 0.15), 0, 1),
        'residual_sugar':       np.clip(np.random.exponential(2+b), 1, 15),
        'chlorides':            np.clip(np.random.normal(0.09-b*0.02, 0.04), 0.012, 0.61),
        'free_sulfur_dioxide':  np.clip(np.random.normal(14+b*5, 9), 1, 72),
        'total_sulfur_dioxide': np.clip(np.random.normal(50-b*5, 30), 6, 289),
        'density':              np.clip(np.random.normal(0.997-b*0.001, 0.002), 0.990, 1.004),
        'pH':                   np.clip(np.random.normal(3.35-b*0.05, 0.15), 2.74, 4.01),
        'sulphates':            np.clip(np.random.normal(0.55+b*0.25, 0.16), 0.33, 2),
        'alcohol':              np.clip(np.random.normal(9.5+b*2.5, 1), 8, 15),
        'quality': q
    })

df = pd.DataFrame(records)
features = ['fixed_acidity','volatile_acidity','citric_acid','residual_sugar',
            'chlorides','free_sulfur_dioxide','total_sulfur_dioxide',
            'density','pH','sulphates','alcohol']

X, y = df[features], df['quality']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# --- 4. Training ---
scaler = StandardScaler()
Xtr = scaler.fit_transform(X_train)
Xte = scaler.transform(X_test)

model = GradientBoostingClassifier(n_estimators=300, learning_rate=0.08, max_depth=5, subsample=0.8, random_state=42)
model.fit(Xtr, y_train)

print(f"Model Training Accuracy: {accuracy_score(y_test, model.predict(Xte)):.4f}")

# --- 5. Save Files into the app directory ---
joblib.dump(model, os.path.join(BASE_DIR, 'model.pkl'))
joblib.dump(scaler, os.path.join(BASE_DIR, 'scaler.pkl'))
joblib.dump(features, os.path.join(BASE_DIR, 'features.pkl'))

print(f"All files successfully saved to {BASE_DIR}")
