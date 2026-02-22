from fastapi import FastAPI
from pydantic import BaseModel
from src.predict import predict_bid

app = FastAPI(title="AI Tender Bid Intelligence API")


class TenderInput(BaseModel):
    Project_Value_Million: float
    Competitor_Count: int
    Company_Experience_Years: int
    Past_Success_Rate: float
    Financial_Strength_Index: float
    Project_Complexity_Index: float
    Political_Risk_Index: float
    Location_Risk_Index: float


@app.get("/")
def home():
    return {"message": "AI Tender Bid Intelligence Running"}


@app.post("/predict")
def predict(data: TenderInput):
    features = [
        data.Project_Value_Million,
        data.Competitor_Count,
        data.Company_Experience_Years,
        data.Past_Success_Rate,
        data.Financial_Strength_Index,
        data.Project_Complexity_Index,
        data.Political_Risk_Index,
        data.Location_Risk_Index
    ]

    return predict_bid(features)