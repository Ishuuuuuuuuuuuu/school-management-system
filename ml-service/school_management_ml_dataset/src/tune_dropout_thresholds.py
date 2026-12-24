from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
STUDENTS_FILE = ROOT / "data" / "synthetic" / "students.csv"
OUTCOMES_FILE = ROOT / "data" / "synthetic" / "dropout_outcomes.csv"
MODELS_DIR = ROOT / "models"

TARGET = "dropout_within_90d"

NUMERIC = [
    "age_years",
    "admission_academic_year",
    "distance_to_school_km",
    "prior_year_score",
    "support_index",
    "fee_delay_count_prior_year",
]

CATEGORICAL = [
    "grade_level",
    "section",
    "transport_mode",
]

FEATURE_SETS = {
    "Set_C_with_support": CATEGORICAL + NUMERIC,
    "Set_C_without_support": [
        f for f in CATEGORICAL + NUMERIC if f != "support_index"
    ],
}

WEIGHTS = {
    "balanced": "balanced",
    "unweighted": None,
}

THRESHOLDS = [round(x, 2) for x in
              [0.05 + i * 0.01 for i in range(91)]]


def load_data():
    students = pd.read_csv(STUDENTS_FILE)
    outcomes = pd.read_csv(OUTCOMES_FILE)

    data = students.merge(
        outcomes[["student_id", TARGET]],
        on="student_id",
        how="inner",
        validate="one_to_one",
    )

    if data["school_id"].isna().any():
        raise ValueError("Missing school IDs.")

    if data[TARGET].isna().any():
        raise ValueError("Missing target labels.")

    return data


def build_model(features, class_weight):
    numeric = [f for f in features if f in NUMERIC]
    categorical = [f for f in features if f in CATEGORICAL]

    preprocessing = ColumnTransformer([
        (
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            numeric,
        ),
        (
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]),
            categorical,
        ),
    ])

    return Pipeline([
        ("preprocessing", preprocessing),
        (
            "classifier",
            LogisticRegression(
                max_iter=2000,
                class_weight=class_weight,
                random_state=42,
            ),
        ),
    ])


def choose_threshold(y_true, probabilities):
    best_threshold = 0.50
    best_f1 = -1

    for threshold in THRESHOLDS:
        predictions = (probabilities >= threshold).astype(int)
        score = f1_score(y_true, predictions, zero_division=0)

        if score > best_f1:
            best_f1 = score
            best_threshold = threshold

    return best_threshold, best_f1


def run_nested_experiment(data):
    outer_cv = LeaveOneGroupOut()
    results = []

    for feature_name, features in FEATURE_SETS.items():
        for weight_name, class_weight in WEIGHTS.items():

            print("\n", "=" * 65)
            print(feature_name, "|", weight_name)
            print("=" * 65)

            for outer_train, outer_test in outer_cv.split(
                data[features],
                data[TARGET],
                data["school_id"],
            ):
                train_data = data.iloc[outer_train].copy()
                test_data = data.iloc[outer_test].copy()

                held_out_school = test_data["school_id"].iloc[0]

                # Inner school-held-out predictions:
                # each training school is predicted by a model
                # that did not train on that school.
                inner_cv = LeaveOneGroupOut()
                oof_probabilities = pd.Series(
                    index=train_data.index,
                    dtype=float,
                )

                for inner_train, inner_valid in inner_cv.split(
                    train_data[features],
                    train_data[TARGET],
                    train_data["school_id"],
                ):
                    inner_train_data = train_data.iloc[inner_train]
                    inner_valid_data = train_data.iloc[inner_valid]

                    inner_model = build_model(features, class_weight)

                    inner_model.fit(
                        inner_train_data[features],
                        inner_train_data[TARGET],
                    )

                    oof_probabilities.loc[inner_valid_data.index] = (
                        inner_model.predict_proba(
                            inner_valid_data[features]
                        )[:, 1]
                    )

                if oof_probabilities.isna().any():
                    raise ValueError("Some inner predictions are missing.")

                threshold, inner_f1 = choose_threshold(
                    train_data[TARGET].to_numpy(),
                    oof_probabilities.to_numpy(),
                )

                # Final model: all four training schools.
                final_model = build_model(features, class_weight)

                final_model.fit(
                    train_data[features],
                    train_data[TARGET],
                )

                test_probabilities = final_model.predict_proba(
                    test_data[features]
                )[:, 1]

                test_predictions = (
                    test_probabilities >= threshold
                ).astype(int)

                y_test = test_data[TARGET]

                result = {
                    "feature_set": feature_name,
                    "class_weight": weight_name,
                    "held_out_school": held_out_school,
                    "selected_threshold": threshold,
                    "inner_training_f1": inner_f1,
                    "test_precision": precision_score(
                        y_test, test_predictions, zero_division=0
                    ),
                    "test_recall": recall_score(
                        y_test, test_predictions, zero_division=0
                    ),
                    "test_f1": f1_score(
                        y_test, test_predictions, zero_division=0
                    ),
                    "test_pr_auc": average_precision_score(
                        y_test, test_probabilities
                    ),
                    "test_roc_auc": roc_auc_score(
                        y_test, test_probabilities
                    ),
                    "test_records": len(test_data),
                }

                results.append(result)

                print(
                    f"{held_out_school} | "
                    f"Threshold={threshold:.2f} | "
                    f"Precision={result['test_precision']:.4f} | "
                    f"Recall={result['test_recall']:.4f} | "
                    f"F1={result['test_f1']:.4f} | "
                    f"PR-AUC={result['test_pr_auc']:.4f} | "
                    f"ROC-AUC={result['test_roc_auc']:.4f}"
                )

    return pd.DataFrame(results)


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    data = load_data()
    results = run_nested_experiment(data)

    output = MODELS_DIR / "nested_threshold_results.csv"
    summary_output = MODELS_DIR / "nested_threshold_summary.csv"

    results.to_csv(output, index=False)

    metrics = [
        "selected_threshold",
        "test_precision",
        "test_recall",
        "test_f1",
        "test_pr_auc",
        "test_roc_auc",
    ]

    summary = (
        results.groupby(["feature_set", "class_weight"])[metrics]
        .agg(["mean", "std"])
        .round(4)
    )

    summary.to_csv(summary_output)

    print("\nFINAL NESTED THRESHOLD RESULTS")
    print(summary)

    print("\nSaved:")
    print(output)
    print(summary_output)

    print("\nReminder:")
    print("- Thresholds were selected using training schools only.")
    print("- Held-out schools were not used for threshold selection.")
    print("- Results are based on synthetic labels.")
    print("- Cutoff and 90-day horizon remain working assumptions.")


if __name__ == "__main__":
    main()
