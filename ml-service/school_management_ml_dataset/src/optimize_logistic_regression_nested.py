
from pathlib import Path

import numpy as np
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
    "Set_C_with_support": {
        "numeric": NUMERIC_FEATURES.copy(),
        "categorical": CATEGORICAL_FEATURES.copy(),
    },

    "Set_C_without_support": {
        "numeric": [
            feature
            for feature in NUMERIC_FEATURES
            if feature != "support_index"
        ],
        "categorical": CATEGORICAL_FEATURES.copy(),
    },
}

CLASS_WEIGHTS = {
    "balanced": "balanced",
    "unweighted": None,
}

# alpha = 1 / C
ALPHA_VALUES = [
    0.001,
    0.01,
    0.1,
    1,
    10,
    100,
    1000,
    10000,
]

# Thresholds are selected using inner OOF predictions only.
THRESHOLD_VALUES = np.arange(
    0.05,
    0.951,
    0.01,
)

RANDOM_STATE = 42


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
        raise ValueError(
            "Student/outcome matching failed."
        )

    if data[TARGET].isna().any():
        raise ValueError("Missing target values.")

    if data["school_id"].isna().any():
        raise ValueError("Missing school IDs.")

    if data["school_id"].nunique() < 3:
        raise ValueError(
            "At least three schools are required "
            "for nested Leave-One-Group-Out validation."
        )

    if set(data[TARGET].unique()) != {0, 1}:
        raise ValueError(
            "Target must contain both classes: 0 and 1."
        )

    print("\nDATASET INFORMATION")
    print("-" * 55)
    print("Records:", len(data))
    print("Schools:", data["school_id"].nunique())
    print("Positive rate:", round(data[TARGET].mean(), 4))

    print("\nSCHOOL DISTRIBUTION")
    print(data["school_id"].value_counts().sort_index())

    return data


# ==================================================
# 3. FEATURE HELPER
# ==================================================

def get_feature_columns(features):

    return (
        features["numeric"]
        + features["categorical"]
    )


# ==================================================
# 4. BUILD MODEL PIPELINE
# ==================================================

def build_model(features, alpha, class_weight):

    numeric = features["numeric"]
    categorical = features["categorical"]

    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median"),
        ),
        (
            "scaler",
            StandardScaler(),
        ),
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent"),
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore"),
        ),
    ])

    preprocessing = ColumnTransformer([
        (
            "numeric",
            numeric_pipeline,
            numeric,
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical,
        ),
    ])

    classifier = LogisticRegression(
        alpha=alpha,
        class_weight=class_weight,
        max_iter=2000,
        random_state=RANDOM_STATE,
    )

    return Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", classifier),
    ])


# ==================================================
# 5. GENERATE INNER OOF PREDICTIONS
# ==================================================

def generate_inner_oof_predictions(
    training_data,
    features,
    alpha,
    class_weight,
    inner_splits,
):

    feature_columns = get_feature_columns(features)

    oof_actual = []
    oof_probabilities = []

    for inner_train, inner_valid in inner_splits:

        train_part = training_data.iloc[inner_train]
        valid_part = training_data.iloc[inner_valid]

        model = build_model(
            features,
            alpha,
            class_weight,
        )

        model.fit(
            train_part[feature_columns],
            train_part[TARGET],
        )

        probabilities = model.predict_proba(
            valid_part[feature_columns]
        )[:, 1]

        oof_actual.extend(
            valid_part[TARGET].tolist()
        )

        oof_probabilities.extend(
            probabilities.tolist()
        )

    return (
        np.asarray(oof_actual),
        np.asarray(oof_probabilities),
    )


# ==================================================
# 6. SELECT THRESHOLD USING INNER OOF PREDICTIONS
# ==================================================

def select_threshold(y_true, probabilities):

    threshold_results = []

    for threshold in THRESHOLD_VALUES:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        score = f1_score(
            y_true,
            predictions,
            zero_division=0,
        )

        precision = precision_score(
            y_true,
            predictions,
            zero_division=0,
        )

        recall = recall_score(
            y_true,
            predictions,
            zero_division=0,
        )

        threshold_results.append({
            "threshold": float(threshold),
            "inner_f1": score,
            "inner_precision": precision,
            "inner_recall": recall,
        })

    threshold_table = pd.DataFrame(threshold_results)

    # Highest F1 wins.
    # If F1 ties, prefer the higher threshold.

    best = threshold_table.sort_values(
        ["inner_f1", "threshold"],
        ascending=[False, False],
    ).iloc[0]

    return best, threshold_table


# ==================================================
# 7. INNER LOOP: SELECT HYPERPARAMETERS
# ==================================================

def select_best_parameters(training_data, features):

    inner_cv = LeaveOneGroupOut()

    feature_columns = get_feature_columns(features)

    inner_splits = list(
        inner_cv.split(
            training_data[feature_columns],
            training_data[TARGET],
            groups=training_data["school_id"],
        )
    )

    candidates = []

    total_candidates = (
        len(CLASS_WEIGHTS) * len(ALPHA_VALUES)
    )

    candidate_number = 0

    for weight_name, class_weight in CLASS_WEIGHTS.items():

        for alpha in ALPHA_VALUES:

            candidate_number += 1

            fold_scores = []

            for inner_train, inner_valid in inner_splits:

                train_part = training_data.iloc[inner_train]
                valid_part = training_data.iloc[inner_valid]

                if train_part[TARGET].nunique() < 2:
                    raise ValueError(
                        "An inner training fold contains "
                        "only one target class."
                    )

                if valid_part[TARGET].nunique() < 2:
                    raise ValueError(
                        "An inner validation fold contains "
                        "only one target class. "
                        "Average precision cannot be "
                        "interpreted normally for this fold."
                    )

                model = build_model(
                    features,
                    alpha,
                    class_weight,
                )

                model.fit(
                    train_part[feature_columns],
                    train_part[TARGET],
                )

                probabilities = model.predict_proba(
                    valid_part[feature_columns]
                )[:, 1]

                score = average_precision_score(
                    valid_part[TARGET],
                    probabilities,
                )

                fold_scores.append(score)

            mean_score = float(np.mean(fold_scores))

            candidates.append({
                "class_weight": weight_name,
                "alpha": alpha,
                "mean_inner_pr_auc": mean_score,
                "std_inner_pr_auc": float(
                    np.std(fold_scores, ddof=1)
                ),
            })

            print(
                f"    Candidate "
                f"{candidate_number}/{total_candidates} | "
                f"Weight={weight_name} | "
                f"Alpha={alpha} | "
                f"Mean inner PR-AUC={mean_score:.5f}",
                flush=True,
            )

    candidate_table = pd.DataFrame(candidates)

    # Hyperparameters are selected using inner PR-AUC.
    # If scores tie, prefer larger alpha.

    best = candidate_table.sort_values(
        ["mean_inner_pr_auc", "alpha"],
        ascending=[False, False],
    ).iloc[0]

    selected_weight = best["class_weight"]
    selected_alpha = float(best["alpha"])

    selected_class_weight = CLASS_WEIGHTS[
        selected_weight
    ]

    # Generate inner OOF probabilities using the
    # selected hyperparameters.
    #
    # These predictions are used only for threshold
    # selection. No outer test records are involved.

    y_inner, inner_probabilities = (
        generate_inner_oof_predictions(
            training_data,
            features,
            selected_alpha,
            selected_class_weight,
            inner_splits,
        )
    )

    best_threshold, threshold_table = select_threshold(
        y_inner,
        inner_probabilities,
    )

    return (
        best,
        candidate_table,
        best_threshold,
        threshold_table,
    )


# ==================================================
# 8. OUTER LOOP: UNSEEN SCHOOL EVALUATION
# ==================================================

def run_nested_experiment(data):

    outer_cv = LeaveOneGroupOut()

    results = []
    selections = []
    threshold_selections = []

    total_runs = (
        len(FEATURE_SETS)
        * data["school_id"].nunique()
    )

    counter = 0

    for feature_name, features in FEATURE_SETS.items():

        feature_columns = get_feature_columns(features)

        print("\n" + "=" * 65)
        print("FEATURE SET:", feature_name)
        print("=" * 65)

        outer_splits = list(
            outer_cv.split(
                data[feature_columns],
                data[TARGET],
                groups=data["school_id"],
            )
        )

        for outer_train, outer_test in outer_splits:

            counter += 1

            training_data = data.iloc[
                outer_train
            ].copy()

            test_data = data.iloc[
                outer_test
            ].copy()

            held_out_school = (
                test_data["school_id"].iloc[0]
            )

            print(
                f"\n[{counter}/{total_runs}] "
                f"Training with other schools; "
                f"testing on {held_out_school}",
                flush=True,
            )

            # --------------------------------------
            # Inner hyperparameter and threshold selection
            # --------------------------------------

            (
                best,
                candidate_table,
                best_threshold,
                threshold_table,
            ) = select_best_parameters(
                training_data,
                features,
            )

            selected_weight = best["class_weight"]
            selected_alpha = float(best["alpha"])
            selected_threshold = float(
                best_threshold["threshold"]
            )

            class_weight_value = CLASS_WEIGHTS[
                selected_weight
            ]

            # --------------------------------------
            # Train on all outer-training schools
            # --------------------------------------

            final_model = build_model(
                features,
                selected_alpha,
                class_weight_value,
            )

            final_model.fit(
                training_data[feature_columns],
                training_data[TARGET],
            )

            # --------------------------------------
            # Evaluate on untouched outer test school
            # --------------------------------------

            probabilities = final_model.predict_proba(
                test_data[feature_columns]
            )[:, 1]

            predictions = (
                probabilities >= selected_threshold
            ).astype(int)

            y_test = test_data[TARGET]

            if y_test.nunique() < 2:
                raise ValueError(
                    f"{held_out_school} has only one "
                    "target class. ROC-AUC cannot be "
                    "calculated for this school."
                )

            result = {
                "feature_set": feature_name,
                "held_out_school": held_out_school,

                "selected_class_weight": selected_weight,
                "selected_alpha": selected_alpha,

                "inner_selected_pr_auc": float(
                    best["mean_inner_pr_auc"]
                ),

                "selected_threshold": selected_threshold,

                "inner_threshold_f1": float(
                    best_threshold["inner_f1"]
                ),

                "inner_threshold_precision": float(
                    best_threshold["inner_precision"]
                ),

                "inner_threshold_recall": float(
                    best_threshold["inner_recall"]
                ),

                "precision": precision_score(
                    y_test,
                    predictions,
                    zero_division=0,
                ),

                "recall": recall_score(
                    y_test,
                    predictions,
                    zero_division=0,
                ),

                "f1": f1_score(
                    y_test,
                    predictions,
                    zero_division=0,
                ),

                "pr_auc": average_precision_score(
                    y_test,
                    probabilities,
                ),

                "roc_auc": roc_auc_score(
                    y_test,
                    probabilities,
                ),

                "test_records": len(test_data),
            }

            results.append(result)

            # Save hyperparameter candidate scores.
            candidate_table["feature_set"] = feature_name
            candidate_table["held_out_school"] = held_out_school
            candidate_table["selected_threshold"] = (
                selected_threshold
            )

            selections.append(candidate_table)

            # Save every threshold's inner OOF performance.
            threshold_table["feature_set"] = feature_name
            threshold_table["held_out_school"] = held_out_school
            threshold_table["selected_threshold"] = (
                selected_threshold
            )

            threshold_selections.append(threshold_table)

            print(
                f"Completed outer fold "
                f"{counter}/{total_runs} | "
                f"School={held_out_school} | "
                f"Weight={selected_weight} | "
                f"Alpha={selected_alpha} | "
                f"Threshold={selected_threshold:.2f} | "
                f"PR-AUC={result['pr_auc']:.4f} | "
                f"ROC-AUC={result['roc_auc']:.4f} | "
                f"F1={result['f1']:.4f}",
                flush=True,
            )

    return (
        pd.DataFrame(results),
        pd.concat(selections, ignore_index=True),
        pd.concat(threshold_selections, ignore_index=True),
    )


# ==================================================
# 9. SAVE RESULTS
# ==================================================

def save_results(
    results,
    selections,
    threshold_selections,
):

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_file = (
        MODELS_DIR / "nested_logistic_results.csv"
    )

    summary_file = (
        MODELS_DIR / "nested_logistic_summary.csv"
    )

    selection_file = (
        MODELS_DIR / "nested_logistic_inner_selections.csv"
    )

    threshold_file = (
        MODELS_DIR / "nested_logistic_threshold_selections.csv"
    )

    results.to_csv(
        results_file,
        index=False,
    )

    selections.to_csv(
        selection_file,
        index=False,
    )

    threshold_selections.to_csv(
        threshold_file,
        index=False,
    )

    metrics = [
        "precision",
        "recall",
        "f1",
        "pr_auc",
        "roc_auc",
        "selected_threshold",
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

    print("\nSELECTED PARAMETERS AND THRESHOLDS")

    print(
        results[
            [
                "feature_set",
                "held_out_school",
                "selected_class_weight",
                "selected_alpha",
                "inner_selected_pr_auc",
                "selected_threshold",
                "inner_threshold_f1",
            ]
        ].to_string(index=False)
    )

    print("\nSAVED FILES")
    print(results_file)
    print(summary_file)
    print(selection_file)
    print(threshold_file)


# ==================================================
# 10. MAIN
# ==================================================

if __name__ == "__main__":

    dataset = load_data()

    (
        results,
        selections,
        threshold_selections,
    ) = run_nested_experiment(dataset)

    save_results(
        results,
        selections,
        threshold_selections,
    )

    print("\nExperiment completed successfully.")

    print("\nIMPORTANT LIMITATIONS:")
    print("- All records and labels are synthetic.")
    print("- The prediction cutoff is a working assumption.")
    print("- The 90-day target horizon is not independently verified.")
    print("- support_index temporal availability is unverified.")
    print("- Thresholds are selected using inner OOF predictions.")
    print("- Outer test schools are not used for threshold selection.")
    print("- Hyperparameters are selected using inner PR-AUC.")
