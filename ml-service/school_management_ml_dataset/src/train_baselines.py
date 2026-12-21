from pathlib import Path
import argparse
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import classification_report, roc_auc_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
import joblib

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "training_ready"
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)

def run_dropout():
    df = pd.read_csv(TRAIN / "dropout_risk_training.csv")
    y = df.pop("dropout_within_90d")
    X = df.drop(columns=["student_id"], errors="ignore")
    cat = X.select_dtypes(include="object").columns.tolist()
    num = X.select_dtypes(exclude="object").columns.tolist()
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat)
    ])
    model = Pipeline([("prep", prep), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    prob = model.predict_proba(Xte)[:,1]
    print(classification_report(yte, pred))
    print("ROC-AUC:", round(roc_auc_score(yte, prob), 4))
    joblib.dump(model, MODELS / "dropout_logistic_baseline.joblib")
    print("WARNING: score is on synthetic data only; not a real-world estimate.")

def run_performance():
    df = pd.read_csv(TRAIN / "performance_prediction_training.csv")
    y = df.pop("marks_obtained")
    X = df.drop(columns=["student_id"], errors="ignore")
    cat = X.select_dtypes(include="object").columns.tolist()
    num = X.select_dtypes(exclude="object").columns.tolist()
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat)
    ])
    model = Pipeline([("prep", prep), ("reg", Ridge())])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=42)
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    print("MAE:", round(mean_absolute_error(yte, pred), 3))
    print("RMSE:", round(mean_squared_error(yte, pred)**.5, 3))
    joblib.dump(model, MODELS / "performance_ridge_baseline.joblib")
    print("WARNING: score is on synthetic data only; not a real-world estimate.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["dropout","performance"], default="dropout")
    args = parser.parse_args()
    (run_dropout if args.task=="dropout" else run_performance)()
