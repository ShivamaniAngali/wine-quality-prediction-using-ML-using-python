
A Python machine learning project that predicts wine quality based on physicochemical properties (such as acidity, residual sugar, pH, and alcohol content).

## Features
- **Automated Training Pipeline:** Scales input features and trains a predictive model from scratch (`train_model.py`).
- **Interactive Prediction App:** Loads serialized model artifacts (`app.py`) to serve real-time wine quality predictions without retraining.

## Project Structure
- `train_model.py` – Preprocesses the wine dataset, applies feature scaling, trains the machine learning model, and exports the `.pkl` artifacts.
- `app.py` – Runs the web interface or API endpoint to accept user inputs and return quality predictions.
- `model.pkl` – The trained machine learning model saved for inference.
- `scaler.pkl` – Fitted feature scaler (e.g., StandardScaler or MinMaxScaler) to normalize new user inputs.
- `features.pkl` – Saved list of feature names and column order expected by the model.

## Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com
cd wine-quality-prediction-using-ML-using-python
```

### 2. Install Dependencies
Install the required Python packages (such as `scikit-learn`, `pandas`, `numpy`, and `flask` or `streamlit`):
```bash
pip install scikit-learn pandas numpy flask streamlit
```

### 3. Train the Model (Optional)
To retrain the model and regenerate the `.pkl` files:
```bash
python train_model.py
```

### 4. Run the Application
```bash
python app.py
```
*(Note: If `app.py` is built with Streamlit, run `streamlit run app.py` instead.)*
