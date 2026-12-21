# ML Data Plan

## A. Dataset strategy: combined

1. **Synthetic core (50,000 students):** use the generated tables in `data/synthetic/` to build and test the end-to-end product.
2. **Public external benchmarks:** download source datasets directly from Kaggle (see provenance register); preserve original files and licenses in a separate local `data/external/` directory.
3. **No false identity joins:** public datasets have unrelated cohorts and identifiers. Train/evaluate on each source separately unless a deliberate, documented schema-harmonization strategy is built.
4. **Real-school calibration:** later obtain authorized, de-identified longitudinal school data and validate on a later academic year or held-out schools.

## B. ML task map

| Task | Training table | Target | Recommended first baseline | Split |
|---|---|---|---|---|
| Dropout risk | dropout_risk_training.csv | dropout_within_90d | Logistic Regression | Group/time-aware |
| Attendance prediction | attendance_prediction_training.csv | target_present | Logistic Regression | Chronological by date/student |
| Enrollment forecasting | enrollment_forecasting_training.csv | enrolled_students | Seasonal-naive / linear trend | Train past years, test latest years |
| Academic performance | performance_prediction_training.csv | marks_obtained | Ridge Regression | Student/group-aware, time-aware |

## C. Important label and leakage caveats

- Synthetic `dropout_within_90d` is generated from an illustrative latent-risk mechanism. It is not a verified school outcome.
- `attendance_prediction_training.csv` predicts current-day presence using a trailing attendance rate. Only features available before the target date may be used.
- Do not use future exam scores, post-outcome intervention status, withdrawal dates, or any future-derived fields as predictors.
- Do not use student IDs as model features.
- Exclude sensitive or proxy attributes unless there is a justified, lawful, reviewed purpose. Evaluate group-level error rates and fairness.
- Attendance and dropout predictions should support human review, never automatic punitive action.
- For intervention effectiveness, the included intervention records are observational synthetic examples. They cannot establish causal impact. A credible causal evaluation needs a defined treatment, comparison strategy, timing, confounder plan, and outcome window.

## D. Production acceptance criteria

Before any real deployment:
1. Agree on target definitions with schools.
2. Verify label quality and outcome follow-up.
3. Establish a chronological or school-held-out test set.
4. Report precision, recall, F1, PR-AUC, calibration, and subgroup performance for classification.
5. Report MAE/RMSE and compare with simple baselines for regression/forecasting.
6. Calibrate risk thresholds to intervention capacity and false-positive costs.
7. Run shadow mode, monitor drift, and document limitations.
