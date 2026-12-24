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


# ==================================================
# 1. PROJECT SETTINGS
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

STUDENTS_FILE = ROOT / "data/synthetic/students.csv"
OUTCOMES_FILE = ROOT / "data/synthetic/dropout_outcomes.csv"
MODELS_DIR = ROOT / "models"

TARGET = "dropout_within_90d"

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

FEATURE_SETS = {
    "Set_C_with_support": (
        CATEGORICAL_FEATURES + NUMERIC_FEATURES
    ),
    "Set_C_without_support": [
        feature
        for feature in CATEGORICAL_FEATURES + NUMERIC_FEATURES
        if feature != "support_index"
    ],
}

CLASS_WEIGHTS = {
    "balanced": "balanced",
    "unweighted": None,
}

ALPHA_VALUES = [100, 10, 1, 0.1, 0.01]
# Keep the threshold fixed for this controlled
# hyperparameter comparison.
FIXED_THRESHOLD = 0.50


# ==================================================
# 2. LOAD DATA
# ==================================================

def load_data():
    students = pd.read_csv(STUDENTS_FILE)
    outcomes = pd.read_csv(OUTCOMES_FILE)

    data = students.merge(
        outcomes[["student_id", TARGET]],
        on="student_id",
        how="inner",
        validate="one_to_one",
    )

    if len(data) != len(students):
        raise ValueError("Student/outcome matching failed.")

    if data[TARGET].isna().any():
        raise ValueError("Missing target values.")

    if data["school_id"].isna().any():
        raise ValueError("Missing school IDs.")

    print("\nDATASET INFORMATION")
    print("-" * 55)
    print("Records:", len(data))
    print("Schools:", data["school_id"].nunique())
    print("Positive rate:", round(data[TARGET].mean(), 4))

    return data


# ==================================================
# 3. BUILD MODEL PIPELINE
# ==================================================

def build_model(features, c_value, class_weight):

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

    return Pipeline([
        ("preprocessing", preprocessing),
        (
            "classifier",
            LogisticRegression(
                LogisticRegression(
                alpha=alpha,
                class_weight=class_weight,
                max_iter=2000,
                random_state=42,
            ),
        ),
    ])


# ==================================================
# 4. INNER LOOP: SELECT HYPERPARAMETERS
# ==================================================

def select_best_parameters(training_data, features):

    inner_cv = LeaveOneGroupOut()

    candidates = []

    for weight_name, class_weight in CLASS_WEIGHTS.items():

        for c_value in C_VALUES:

            fold_scores = []

            for inner_train, inner_valid in inner_cv.split(
                training_data[features],
                training_data[TARGET],
                training_data["school_id"],
            ):

                train_part = training_data.iloc[inner_train]
                valid_part = training_data.iloc[inner_valid]

                model = build_model(
                    features,
                    c_value,
                    class_weight,
                )

                model.fit(
                    train_part[features],
                    train_part[TARGET],
                )

                probabilities = model.predict_proba(
                    valid_part[features]
                )[:, 1]

                score = average_precision_score(
                    valid_part[TARGET],
                    probabilities,
                )

                fold_scores.append(score)

            candidates.append({
                "class_weight": weight_name,
                "C": c_value,
                "mean_inner_pr_auc": sum(fold_scores) / len(fold_scores),
                "std_inner_pr_auc": pd.Series(fold_scores).std(),
            })

    candidate_table = pd.DataFrame(candidates)

    # Select using inner validation PR-AUC only.
    best = candidate_table.sort_values(
        ["mean_inner_pr_auc", "C"],
        ascending=[False, True],
    ).iloc[0]

    return best, candidate_table


# ==================================================
# 5. OUTER LOOP: UNSEEN SCHOOL EVALUATION
# ==================================================

def run_nested_experiment(data):

    outer_cv = LeaveOneGroupOut()

    results = []
    selections = []

    total_runs = len(FEATURE_SETS) * data["school_id"].nunique()
    counter = 0

    for feature_name, features in FEATURE_SETS.items():

        print("\n" + "=" * 65)
        print("FEATURE SET:", feature_name)
        print("=" * 65)

        for outer_train, outer_test in outer_cv.split(
            data[features],
            data[TARGET],
            data["school_id"],
        ):

            counter += 1

            training_data = data.iloc[outer_train].copy()
            test_data = data.iloc[outer_test].copy()

            held_out_school = test_data["school_id"].iloc[0]

            # Select parameters using training schools only.
            best, candidate_table = select_best_parameters(
                training_data,
                features,
            )

            selected_weight = best["class_weight"]
            selected_c = float(best["C"])

            class_weight_value = CLASS_WEIGHTS[selected_weight]

            # Final training using all outer-training schools.
            final_model = build_model(
                features,
                selected_c,
                class_weight_value,
            )

            final_model.fit(
                training_data[features],
                training_data[TARGET],
            )

            # Evaluate on the untouched outer test school.
            probabilities = final_model.predict_proba(
                test_data[features]
            )[:, 1]

            predictions = (
                probabilities >= FIXED_THRESHOLD
            ).astype(int)

            y_test = test_data[TARGET]

            result = {
                "feature_set": feature_name,
                "held_out_school": held_out_school,
                "selected_class_weight": selected_weight,
                "selected_C": selected_c,
                "inner_selected_pr_auc": float(
                    best["mean_inner_pr_auc"]
                ),
                "threshold": FIXED_THRESHOLD,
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
                "test_records": len(test_data),
            }

            results.append(result)

            candidate_table["feature_set"] = feature_name
            candidate_table["held_out_school"] = held_out_school
            selections.append(candidate_table)

            print(
                f"[{counter}/{total_runs}] "
                f"Test school={held_out_school} | "
                f"Weight={selected_weight} | "
                f"C={selected_c} | "
                f"PR-AUC={result['pr_auc']:.4f} | "
                f"ROC-AUC={result['roc_auc']:.4f} | "
                f"F1={result['f1']:.4f}"
            )

    return (
        pd.DataFrame(results),
        pd.concat(selections, ignore_index=True),
    )


# ==================================================
# 6. SAVE RESULTS
# ==================================================

def save_results(results, selections):

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    results_file = (
        MODELS_DIR / "nested_logistic_results.csv"
    )

    summary_file = (
        MODELS_DIR / "nested_logistic_summary.csv"
    )

    selection_file = (
        MODELS_DIR / "nested_logistic_inner_selections.csv"
    )

    results.to_csv(results_file, index=False)
    selections.to_csv(selection_file, index=False)

    metrics = [
        "precision",
        "recall",
        "f1",
        "pr_auc",
        "roc_auc",
    ]

    summary = (
        results.groupby("feature_set")[metrics]
        .agg(["mean", "std"])
        .round(4)
    )

    summary.to_csv(summary_file)

    print("\n" + "=" * 65)
    print("NESTED LOGISTIC REGRESSION RESULTS")
    print("=" * 65)

    print(results.to_string(index=False))

    print("\nSUMMARY")
    print(summary.to_string())

    print("\nSELECTED PARAMETERS")
    print(
        results[
            [
                "feature_set",
                "held_out_school",
                "selected_class_weight",
                "selected_C",
                "inner_selected_pr_auc",
            ]
        ].to_string(index=False)
    )

    print("\nSAVED FILES")
    print(results_file)
    print(summary_file)
    print(selection_file)


# ==================================================
# 7. MAIN
# ==================================================

if __name__ == "__main__":

    dataset = load_data()

    results, selections = run_nested_experiment(dataset)

    save_results(results, selections)

    print("\nExperiment completed successfully.")

    print("\nIMPORTANT LIMITATIONS:")
    print("- All records and labels are synthetic.")
    print("- The prediction cutoff is a working assumption.")
    print("- The 90-day target horizon is not independently verified.")
    print("- support_index temporal availability is unverified.")
    print("- Threshold is fixed at 0.50 in this experiment.")
    print("- Hyperparameters were selected inside training schools.")
