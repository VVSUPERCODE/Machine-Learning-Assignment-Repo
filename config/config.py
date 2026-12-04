from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_REFERENCE = ROOT / "data" / "reference"
ARTIFACTS = ROOT / "artifacts"
MONITORING = ROOT / "monitoring"
MONITORING_LOGS = MONITORING / "logs"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
METRICS_DIR = REPORTS / "metrics"

RAW_FILE = DATA_RAW / "telco_churn.csv"
RAW_SOURCE_FILE = DATA_RAW / "data_source.json"
SAMPLE_INPUT = ROOT / "data" / "new_customers.csv"

DATA_URLS = [
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv",
    "https://raw.githubusercontent.com/treselle-systems/customer_churn_analysis/master/WA_Fn-UseC_-Telco-Customer-Churn.csv",
]
EXPECTED_ROWS = 7043

SEED = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15

TARGET = "Churn"
ID_COL = "customerID"
NUMERIC_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
REQUIRED_COLUMNS = [ID_COL] + FEATURES + [TARGET]

MODEL_VERSION = "1.0.0"
TARGET_PRECISION = 0.50

# Risk bands (documented heuristic, not calibrated guarantees):
# Low: p < RISK_LOW_MAX | Medium: RISK_LOW_MAX <= p < tuned threshold | High: p >= tuned threshold
RISK_LOW_MAX = 0.30

# Drift heuristics
PSI_LOW = 0.10
PSI_HIGH = 0.20
KS_ALPHA = 0.05
PSI_BINS = 10
