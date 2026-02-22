import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data(path):
    df = pd.read_csv(path)

    X = df.drop(["Bid_Win", "Recommended_Markup_Percent"], axis=1)
    y_class = df["Bid_Win"]
    y_reg = df["Recommended_Markup_Percent"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_class_train, y_class_test, y_reg_train, y_reg_test = train_test_split(
        X_scaled,
        y_class,
        y_reg,
        test_size=0.2,
        random_state=42
    )

    return (
        X_train,
        X_test,
        y_class_train,
        y_class_test,
        y_reg_train,
        y_reg_test,
        scaler
    )