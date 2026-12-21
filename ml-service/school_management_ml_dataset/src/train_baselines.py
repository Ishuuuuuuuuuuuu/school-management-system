
from pathlib import Path

import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
)

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "training_ready"
SYNTHETIC = ROOT / "data" / "synthetic"
MODELS = ROOT / "models"

MODELS.mkdir(exist_ok=True)

TARGET = "dropout_within_90d"

FEATURES = [
    "grade_level",
    "admission_academic_year",
    "prior_year_score",
    "fee_delay_count_prior_year",
]


def load_data():
    dropout = pd.read_csv(TRAIN / "dropout_risk_training.csv")
    students = pd.read_csv(SYNTHETIC / "students.csv")

    school_info = students[["student_id", "school_id"]]

    df = dropout.merge(
        school_info,
        on="student_id",
        how="left",
        validate="one_to_one",
    )

    if df["school_id"].isna().any():
        raise ValueError("Some students could not be matched to a school.")

    if df[TARGET].isna().any():
        raise ValueError("Target contains missing values.")

    return df


def build_model(class_weight="balanced"):
    preprocessing = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                FEATURES,
            )
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight=class_weight,
                    random_state=42,
                ),
            ),
        ]
    )


def run_dropout():
    df = load_data()

    X = df[FEATURES]
    y = df[TARGET]
    groups = df["school_id"]

        logo = LeaveOneGroupOut()

    experiment_settings = {
        "balanced": "balanced",
        "unweighted": None,
    }

    all_results = []
    
    print("DROPOUT SYNTHETIC-LABEL CLASSIFICATION")
    print("=" * 55)
    print("Total records:", len(df))
    print("Features:", FEATURES)
    print("Schools:", sorted(groups.unique()))

    for fold, (train_idx, test_idx) in enumerate(
        logo.split(X, y, groups), start=1
    ):
        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        test_school = groups.iloc[test_idx].iloc[0]

        model = build_model()
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        pr_auc = average_precision_score(y_test, probabilities)
        roc_auc = roc_auc_score(y_test, probabilities)

        fold_results.append(
            {
                "school": test_school,
                "precision": precision_score(
                    y_test, predictions, zero_division=0
                ),
                "recall": recall_score(
                    y_test, predictions, zero_division=0
                ),
                "f1": f1_score(
                    y_test, predictions, zero_division=0
                ),
                "pr_auc": pr_auc,
                "roc_auc": roc_auc,
            }
        )

        print(f"\nFOLD {fold}: TEST SCHOOL {test_school}")
        print("-" * 55)

        print(
            classification_report(
                y_test,
                predictions,
                labels=[0, 1],
                zero_division=0,
            )
        )

        print("Confusion matrix:")
        print(confusion_matrix(y_test, predictions, labels=[0, 1]))
        print("PR-AUC:", round(pr_auc, 4))
        print("ROC-AUC:", round(roc_auc, 4))

    results = pd.DataFrame(fold_results)

    results.to_csv(
        MODELS / "dropout_school_holdout_results.csv",
        index=False,
    )

    print("\nMEAN METRICS ACROSS FIVE SCHOOLS")
    print("=" * 55)

    print(
        results[
            ["precision", "recall", "f1", "pr_auc", "roc_auc"]
        ].mean().round(4)
    )

    print("\nSCHOOL-WISE RESULTS")
    print(results.round(4).to_string(index=False))

    print(
        "\nLIMITATION: These results measure classification of "
        "synthetic labels, not verified future dropout prediction."
    )


if __name__ == "__main__":
    run_dropout()
