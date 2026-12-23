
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

    thresholds = [0.20, 0.30, 0.40, 0.50, 0.60]

    all_results = []
    threshold_results = []

    print("DROPOUT SYNTHETIC-LABEL CLASSIFICATION")
    print("=" * 55)
    print("Total records:", len(df))
    print("Features:", FEATURES)
    print("Schools:", sorted(groups.unique()))

    for experiment_name, class_weight in experiment_settings.items():

        print(f"\n{'=' * 55}")
        print(f"EXPERIMENT: {experiment_name.upper()}")
        print(f"{'=' * 55}")

        fold_results = []

        for fold, (train_idx, test_idx) in enumerate(
            logo.split(X, y, groups), start=1
        ):
            X_train = X.iloc[train_idx]
            X_test = X.iloc[test_idx]

            y_train = y.iloc[train_idx]
            y_test = y.iloc[test_idx]

            test_school = groups.iloc[test_idx].iloc[0]

            model = build_model(class_weight=class_weight)
            model.fit(X_train, y_train)

            predictions = model.predict(X_test)
            probabilities = model.predict_proba(X_test)[:, 1]

            # Threshold analysis for the balanced model
            if experiment_name == "balanced":
                for threshold in thresholds:
                    threshold_predictions = (
                        probabilities >= threshold
                    ).astype(int)

                    threshold_results.append(
                        {
                            "threshold": threshold,
                            "school": test_school,
                            "precision": precision_score(
                                y_test,
                                threshold_predictions,
                                zero_division=0,
                            ),
                            "recall": recall_score(
                                y_test,
                                threshold_predictions,
                                zero_division=0,
                            ),
                            "f1": f1_score(
                                y_test,
                                threshold_predictions,
                                zero_division=0,
                            ),
                            "false_positives": int(
                                (
                                    (y_test == 0)
                                    & (threshold_predictions == 1)
                                ).sum()
                            ),
                            "true_positives": int(
                                (
                                    (y_test == 1)
                                    & (threshold_predictions == 1)
                                ).sum()
                            ),
                            "false_negatives": int(
                                (
                                    (y_test == 1)
                                    & (threshold_predictions == 0)
                                ).sum()
                            ),
                        }
                    )

            pr_auc = average_precision_score(y_test, probabilities)
            roc_auc = roc_auc_score(y_test, probabilities)

            fold_results.append(
                {
                    "experiment": experiment_name,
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
            print("Confusion matrix:")
            print(confusion_matrix(y_test, predictions, labels=[0, 1]))
            print("PR-AUC:", round(pr_auc, 4))
            print("ROC-AUC:", round(roc_auc, 4))

        all_results.extend(fold_results)

    results = pd.DataFrame(all_results)

    results.to_csv(
        MODELS / "dropout_comparison_results.csv",
        index=False,
    )
    threshold_df = pd.DataFrame(threshold_results)

    threshold_df.to_csv(
        MODELS / "dropout_threshold_results.csv",
        index=False,
    )

    print("\nTHRESHOLD ANALYSIS — BALANCED MODEL")
    print("=" * 55)

    threshold_summary = threshold_df.groupby("threshold")[
        [
            "precision",
            "recall",
            "f1",
            "false_positives",
            "true_positives",
            "false_negatives",
        ]
    ].mean()

    print(threshold_summary.round(4))
    print("\nMEAN METRICS ACROSS FIVE SCHOOLS")
    print("=" * 55)

    summary = results.groupby("experiment")[
        ["precision", "recall", "f1", "pr_auc", "roc_auc"]
    ].mean()

    print(summary.round(4))

    print("\nSCHOOL-WISE RESULTS")
    print(results.round(4).to_string(index=False))

    print(
        "\nLIMITATION: These results measure classification of "
        "synthetic labels, not verified future dropout prediction."
    )


if __name__ == "__main__":
    run_dropout()
