from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib
import os

app = Flask(__name__)

MODEL_FILE = 'iforest.joblib'
SCALER_FILE = 'scaler.joblib'

# Simple rule check
def rule_score(row):
    score = 0
    rules = []
    amt = row.get('Amount', 0)
    vendor = str(row.get('Vendor','')).lower()
    if amt > 100000:
        rules.append('Large Amount')
        score += 0.4
    if any(k in vendor for k in ['shady','fake','xyz']):
        rules.append('Blacklisted Vendor')
        score += 0.25
    return rules, min(score,1.0)

# Featurize
def featurize(df):
    df['delta_balance'] = -df['Amount']
    df['amount_over_balance'] = df['Amount']/1  # placeholder
    X = df[['Amount','delta_balance','amount_over_balance']].values
    return X

# Train model
def train_model(df):
    X = featurize(df)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    model = IsolationForest(n_estimators=100, contamination=0.01, random_state=42)
    model.fit(Xs)
    joblib.dump(model, MODEL_FILE)
    joblib.dump(scaler, SCALER_FILE)
    return model, scaler

# Load model
def load_model():
    if os.path.exists(MODEL_FILE):
        model = joblib.load(MODEL_FILE)
        scaler = joblib.load(SCALER_FILE)
        return model, scaler
    return None, None

MODEL, SCALER = load_model()

@app.route('/score', methods=['POST'])
def score():
    payload = request.get_json()
    df = pd.DataFrame([payload])
    rules, rscore = rule_score(df.iloc[0])
    ml_score = 0
    if MODEL and SCALER:
        X = featurize(df)
        Xs = SCALER.transform(X)
        score_raw = MODEL.decision_function(Xs)[0]
        ml_score = 1.0 - (1.0/(1+np.exp(-score_raw*10)))
    combined = 0.5*rscore + 0.5*ml_score
    level = 'LOW' if combined<0.4 else 'MEDIUM' if combined<0.75 else 'HIGH'
    return jsonify({'rules':rules, 'rule_score':rscore, 'ml_score':ml_score, 'combined_score':combined, 'risk_level':level})

if __name__ == '__main__':
    app.run(debug=True)
