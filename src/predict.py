import joblib
import numpy as np

clf = joblib.load("models/bid_classifier.pkl")
reg = joblib.load("models/markup_regressor.pkl")
scaler = joblib.load("models/scaler.pkl")


def predict_bid(features):
    features_array = np.array(features).reshape(1, -1)
    scaled = scaler.transform(features_array)

    win_probability = clf.predict_proba(scaled)[0][1]
    markup = reg.predict(scaled)[0]

    if win_probability > 0.7:
        risk_level = "Low"
    elif win_probability > 0.4:
        risk_level = "Medium"
    else:
        risk_level = "High"

    return {
        "win_probability": round(float(win_probability), 2),
        "recommended_markup_percent": round(float(markup), 2),
        "risk_level": risk_level
    }