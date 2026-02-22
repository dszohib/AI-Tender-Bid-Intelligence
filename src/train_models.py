import os
import joblib
import xgboost as xgb
from sklearn.metrics import classification_report, mean_absolute_error
from preprocess import load_data

# Ensure models folder exists
os.makedirs("models", exist_ok=True)

X_train, X_test, y_class_train, y_class_test, y_reg_train, y_reg_test, scaler = load_data("data/tender_dataset.csv")

# ---------------- Classification Model ----------------
clf = xgb.XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    random_state=42
)

clf.fit(X_train, y_class_train)

preds = clf.predict(X_test)
print("----- Classification Report -----")
print(classification_report(y_class_test, preds))

# ---------------- Regression Model ----------------
reg = xgb.XGBRegressor(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    random_state=42
)

reg.fit(X_train, y_reg_train)

reg_preds = reg.predict(X_test)
print("Markup MAE:", mean_absolute_error(y_reg_test, reg_preds))

# Save models
joblib.dump(clf, "models/bid_classifier.pkl")
joblib.dump(reg, "models/markup_regressor.pkl")
joblib.dump(scaler, "models/scaler.pkl")

print("Models saved successfully.")