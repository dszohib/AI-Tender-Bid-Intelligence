import pandas as pd
import numpy as np

np.random.seed(42)

def generate_dataset(n=5000):
    df = pd.DataFrame()

    df["Project_Value_Million"] = np.random.uniform(5, 500, n)
    df["Competitor_Count"] = np.random.randint(1, 15, n)
    df["Company_Experience_Years"] = np.random.randint(1, 40, n)
    df["Past_Success_Rate"] = np.random.uniform(0.2, 0.9, n)
    df["Financial_Strength_Index"] = np.random.uniform(0.3, 1.0, n)
    df["Project_Complexity_Index"] = np.random.uniform(0.1, 1.0, n)
    df["Political_Risk_Index"] = np.random.uniform(0.0, 1.0, n)
    df["Location_Risk_Index"] = np.random.uniform(0.0, 1.0, n)

    # ---- Win Probability Logic ----
    win_score = (
        0.3 * df["Past_Success_Rate"] +
        0.2 * df["Financial_Strength_Index"] +
        0.2 * (df["Company_Experience_Years"] / 40) -
        0.1 * (df["Competitor_Count"] / 15) -
        0.1 * df["Political_Risk_Index"] -
        0.1 * df["Project_Complexity_Index"]
    )

    win_probability = win_score + np.random.normal(0, 0.05, n)
    df["Bid_Win"] = (win_probability > 0.4).astype(int)

    # ---- Markup Regression Logic ----
    markup = (
        0.15 * df["Project_Complexity_Index"] +
        0.1 * df["Political_Risk_Index"] +
        0.05 * df["Location_Risk_Index"] -
        0.1 * df["Competitor_Count"]/15
    )

    df["Recommended_Markup_Percent"] = np.clip(markup*100, 5, 30)

    return df

if __name__ == "__main__":
    df = generate_dataset()
    df.to_csv("data/tender_dataset.csv", index=False)
    print("Tender dataset generated.")