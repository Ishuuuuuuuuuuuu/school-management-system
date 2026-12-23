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


# --------------------------------------------------
# 1. PATHS AND EXPERIMENT SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

STUDENTS_FILE = ROOT / "data" / "synthetic" / "students.csv"
OUTCOMES_FILE = ROOT / "data" / "synthetic" / "dropout_outcomes.csv"
MODELS_DIR = ROOT / "models"

TARGET = "dropout_within_90d"

# Working assumption supplied by the manager:
# Prediction cutoff: end of 2 September 2026
# Prediction window: 3 September to 1 December 2026
#
# These dates are assumptions, not independently verified
# by the synthetic dataset's documentation.

NUMERIC_FEATURES = [
    "age_years",
    "admission_academic_year",
    "distance_to_school_km",
    "prior_year_score",
    "support_index",
    "fee_delay_count_prior_year",
]

CATEGORICAL_FEATURES = [
    "grade_level",
    "section",
    "transport_mode",
]

SET_C_WITH_SUPPORT = CATEGORICAL_FEATURES + NUMERIC_FEATURES

SET_C_WITHOUT_SUPPORT = [
    feature
    for feature in SET_C_WITH_SUPPORT
    if feature != "support_index"
]

# Compare balanced and unweighted Logistic Regression.
CLASS_WEIGHT_OPTIONS = {
    "balanced": "balanced",
    "unweighted": None,
}


# --------------------------------------------------
# 2. LOAD AND PREPARE DATA
# --------------------------------------------------

def load_data():
    students = pd.read_csv(STUDENTS_FILE)
    outcomes = pd.read_csv(OUTCOMES_FILE)

    if students["student_id"].duplicated().any():
        raise ValueError("Duplicate student IDs found in students.csv.")

    if outcomes["student_id"].duplicated().any():
        raise ValueError("Duplicate student IDs found in dropout_outcomes.csv.")

    data = students.merge(
        outcomes[["student_id", TARGET]],
        on="student_id",
        how="inner",
        validate="one_to_one",
    )

    if len(data) != len(students):
        raise ValueError("Some student records did not match dropout outcomes.")

    if data["school_id"].isna().any():
        raise ValueError("Missing school_id values found.")

    if data[TARGET].isna().any():
        raise ValueError("Missing target values found.")

    if set(data[TARGET].unique()) != {0, 1}:
        raise ValueError("The target must contain both 0 and 1.")

    print("\nDATASET CHECK")
    print("-" * 50)
    print("Matched records:", len(data))
    print("Unique students:", data["student_id"].nunique())
    print("Schools:", data["school_id"].nunique())
    print("Target distribution:")
    print(data[TARGET].value_counts().sort_index().to_string())
    print("Positive rate:", round(data[TARGET].mean(), 4))

    return data


# --------------------------------------------------
# 3. BUILD LOGISTIC REGRESSION PIPELINE
# --------------------------------------------------

def build_model(features, class_weight):
    numeric = [
        feature for feature in features
        if feature in NUMERIC_FEATURES
    ]

    categorical = [
        feature for feature in features
        if feature in CATEGORICAL_FEATURES
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessing = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric),
        ("categorical", categorical_pipeline, categorical),
    ])

    model = Pipeline([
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

    return model


# --------------------------------------------------
# 4. RUN FIVE-SCHOOL HOLDOUT EXPERIMENT
# --------------------------------------------------

def run_experiment(data):
    feature_sets = {
        "Set_C_with_support": SET_C_WITH_SUPPORT,
        "Set_C_without_support": SET_C_WITHOUT_SUPPORT,
    }

    groups = data["school_id"]
    y = data[TARGET]

    logo = LeaveOneGroupOut()

    fold_results = []

    total_runs = (
        len(feature_sets)
        * len(CLASS_WEIGHT_OPTIONS)
        * data["school_id"].nunique()
    )

    run_number = 0

    for feature_set_name, features in feature_sets.items():

        for weight_name, class_weight in CLASS_WEIGHT_OPTIONS.items():

            print("\n" + "=" * 65)
            print("FEATURE SET:", feature_set_name)
            print("CLASS WEIGHT:", weight_name)
            print("FEATURE COUNT:", len(features))
            print("=" * 65)

            for train_index, test_index in logo.split(
                data[features],
                y,
                groups,
            ):
                run_number += 1

                X_train = data.iloc[train_index][features]
                X_test = data.iloc[test_index][features]

                y_train = y.iloc[train_index]
                y_test = y.iloc[test_index]

                held_out_school = data.iloc[test_index][
                    "school_id"
                ].iloc[0]

                model = build_model(features, class_weight)

                model.fit(X_train, y_train)

                probabilities = model.predict_proba(X_test)[:, 1]
                predictions = (probabilities >= 0.50).astype(int)

                result = {
                    "feature_set": feature_set_name,
                    "class_weight": weight_name,
                    "held_out_school": held_out_school,
                    "train_records": len(train_index),
                    "test_records": len(test_index),
                    "feature_count": len(features),
                    "precision": precision_score(
                        y_test, predictions, zero_division=0
                    ),
                    "recall": recall_score(
                        y_test, predictions, zero_division=0
                    ),
                    "f1": f1_score(
                        y_test, predictions, zero_division=0
                    ),
                    "pr_auc": average_precision_score(
                        y_test, probabilities
                    ),
                    "roc_auc": roc_auc_score(
                        y_test, probabilities
                    ),
                }

                fold_results.append(result)

                print(
                    f"[{run_number}/{total_runs}] "
                    f"{held_out_school} | "
                    f"Precision={result['precision']:.4f} | "
                    f"Recall={result['recall']:.4f} | "
                    f"F1={result['f1']:.4f} | "
                    f"PR-AUC={result['pr_auc']:.4f} | "
                    f"ROC-AUC={result['roc_auc']:.4f}"
                )

    return pd.DataFrame(fold_results)


# --------------------------------------------------
# 5. SAVE RESULTS AND SUMMARY
# --------------------------------------------------

def save_results(results):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    fold_file = MODELS_DIR / "set_c_school_results.csv"
    summary_file = MODELS_DIR / "set_c_summary.csv"
    sensitivity_file = MODELS_DIR / "support_index_sensitivity.csv"

    results.to_csv(fold_file, index=False)

    metric_columns = [
        "precision",
        "recall",
        "f1",
        "pr_auc",
        "roc_auc",
    ]

    summary = (
        results.groupby(["feature_set", "class_weight"])[metric_columns]
        .agg(["mean", "std"])
        .round(4)
    )

    summary.to_csv(summary_file)

    sensitivity = (
        results.groupby(["feature_set", "class_weight"])[
            ["pr_auc", "roc_auc", "precision", "recall", "f1"]
        ]
        .mean()
        .reset_index()
        .round(4)
    )

    sensitivity.to_csv(sensitivity_file, index=False)

    print("\n" + "=" * 65)
    print("FINAL MEAN RESULTS")
    print("=" * 65)
    print(sensitivity.to_string(index=False))

    print("\nSAVED FILES")
    print(f"1. {fold_file}")
    print(f"2. {summary_file}")
    print(f"3. {sensitivity_file}")


# --------------------------------------------------
# 6. MAIN
# --------------------------------------------------

if __name__ == "__main__":
    dataset = load_data()
    results = run_experiment(dataset)
    save_results(results)

    print("\nExperiment completed.")
    print("Reminder: the dataset and labels are synthetic.")
    print("The prediction cutoff and 90-day horizon are working assumptions.")
    print("support_index availability before the cutoff is unverified.")
