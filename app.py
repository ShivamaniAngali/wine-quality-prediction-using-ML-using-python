import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

# --- 1. Robust Path Handling ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def load_file(name):
    path = os.path.join(BASE_DIR, name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing {name} at {path}. Run train_model.py first!")
    return joblib.load(path)

try:
    model    = load_file('model.pkl')
    scaler   = load_file('scaler.pkl')
    features = load_file('features.pkl')
except Exception as e:
    print(f"CRITICAL ERROR: {e}")
    model = scaler = features = None

QUALITY_LABELS = {
    3: {"label": "Poor",      "emoji": "😞", "color": "#c0392b", "desc": "Significant flaws detected. Not recommended."},
    4: {"label": "Below Avg", "emoji": "😕", "color": "#e74c3c", "desc": "Below average quality with noticeable defects."},
    5: {"label": "Average",   "emoji": "😐", "color": "#e67e22", "desc": "Standard table wine. Acceptable quality."},
    6: {"label": "Good",      "emoji": "🙂", "color": "#f1c40f", "desc": "Good quality with pleasant characteristics."},
    7: {"label": "Very Good", "emoji": "😊", "color": "#2ecc71", "desc": "Very good wine with complex flavors."},
    8: {"label": "Excellent", "emoji": "🤩", "color": "#8e44ad", "desc": "Excellent! Premium wine with outstanding character."},
}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not model:
        return jsonify({'error': 'Model not loaded on server'}), 500
        
    data = request.get_json()
    try:
        # Convert incoming JSON to a list of floats based on the training feature order
        values = [float(data[f]) for f in features]
        
        # Reshape for a single prediction (1, N)
        arr = np.array(values).reshape(1, -1)
        
        # IMPORTANT: Scale the data using the training scaler
        arr_scaled = scaler.transform(arr)
        
        # Predict class
        quality_pred = model.predict(arr_scaled)[0]
        quality = int(quality_pred)
        
        # Get probabilities for all classes
        proba = model.predict_proba(arr_scaled)[0]
        classes = model.classes_
        
        # Format probabilities: {"5": 42.6, "6": 39.9, ...}
        probabilities = {str(int(c)): round(float(p) * 100, 1) for c, p in zip(classes, proba)}
        
        # Get metadata for the predicted class
        info = QUALITY_LABELS.get(quality, QUALITY_LABELS[5])
        
        return jsonify({
            'quality': quality,
            'label':   info['label'],
            'emoji':   info['emoji'],
            'color':   info['color'],
            'desc':    info['desc'],
            'probabilities': probabilities
        })
        
    except KeyError as e:
        return jsonify({'error': f'Missing feature in request: {str(e)}'}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/feature_importance')
def feature_importance():
    if not model:
        return jsonify({'error': 'Model not loaded'}), 500
        
    importances = dict(zip(features, model.feature_importances_))
    sorted_imp = sorted(importances.items(), key=lambda x: x[1], reverse=True)
    
    return jsonify([
        {'feature': k.replace('_', ' ').title(), 'importance': round(v * 100, 2)}
        for k, v in sorted_imp
    ])

if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=3000)
