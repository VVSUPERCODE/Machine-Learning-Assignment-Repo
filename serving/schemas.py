from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

Cat = Field(min_length=1, max_length=64)


class CustomerRecord(BaseModel):
    """One customer. customerID is NOT required; an optional record_id is echoed back for tracking."""
    model_config = ConfigDict(extra="ignore", json_schema_extra={"example": {
        "record_id": "demo-1", "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
        "tenure": 5, "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
        "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
        "StreamingTV": "Yes", "StreamingMovies": "Yes", "Contract": "Month-to-month",
        "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check", "MonthlyCharges": 89.1,
        "TotalCharges": 420.5}})

    record_id: Optional[str] = Field(default=None, max_length=64)
    gender: str = Cat
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: str = Cat
    Dependents: str = Cat
    tenure: int = Field(ge=0, le=600, description="Months with the company")
    PhoneService: str = Cat
    MultipleLines: str = Cat
    InternetService: str = Cat
    OnlineSecurity: str = Cat
    OnlineBackup: str = Cat
    DeviceProtection: str = Cat
    TechSupport: str = Cat
    StreamingTV: str = Cat
    StreamingMovies: str = Cat
    Contract: str = Cat
    PaperlessBilling: str = Cat
    PaymentMethod: str = Cat
    MonthlyCharges: float = Field(ge=0, le=100000)
    TotalCharges: Optional[float] = Field(default=None, ge=0, le=10_000_000,
                                          description="May be null for brand-new customers")


class PredictionResponse(BaseModel):
    record_id: Optional[str] = None
    prediction: str
    churn_probability: float
    threshold: float
    risk_category: str
    warnings: list[str] = []
    model_version: str
    note: str = "Probabilistic estimate for prioritizing retention outreach; not a guaranteed outcome."


class BatchRequest(BaseModel):
    records: list[CustomerRecord] = Field(min_length=1, max_length=5000)


class BatchResponse(BaseModel):
    count: int
    model_version: str
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: Optional[str] = None
    detail: Optional[str] = None
