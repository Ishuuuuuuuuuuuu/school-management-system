# ML Data Leakage and Evaluation Rules

## 1. General Rules

- Never use student_id as a model feature.
- Never use information collected after the prediction cutoff.
- Keep target variables out of the feature matrix.
- Fit preprocessing only on training data.
- Keep synthetic and external datasets separate unless a valid
  harmonization process is documented.
- Record dataset version, feature list, split strategy, and metrics.

## 2. Dropout Risk

Target: dropout_within_90d

- The target is synthetic and is not a verified real-world outcome.
- The exact prediction cutoff and 90-day index date are not documented.
- Exclude student_id and intervention records.
- Exclude current examination summaries until their dates are verified.
- Review prior_year_score and fee_delay_count_prior_year for temporal validity.
- Review support_index before using it.
- Attendance summaries may only be used when their observation window
  is confirmed to end before the prediction cutoff.
- Review sensitive and proxy variables before inclusion.
- Do not interpret synthetic model scores as real-world performance.

## 3. Attendance Prediction

Target: target_present

- Use only information available before attendance_date.
- Do not use the target day's status or future attendance records.
- Exclude student_id as a predictor.
- Evaluate chronologically by attendance_date.

## 4. Enrollment Forecasting

Target: enrolled_students

- Define the forecast origin before selecting predictors.
- Do not use new_admissions or withdrawals if they are not known
  at that forecast origin.
- Train on earlier academic years and test on later years.
- Compare with a simple forecasting baseline.

## 5. Academic Performance Prediction

Target: marks_obtained

- Exclude student_id as a predictor.
- Do not use information from the target examination or later terms.
- Use student-grouped evaluation to prevent the same student appearing
  in both training and test sets.
- The current dataset contains only academic year 2026.
- Future academic-year generalization cannot currently be evaluated.

## 6. Human Review and Fairness

- Attendance and dropout predictions are decision-support signals only.
- Never use predictions for automatic punishment, exclusion, or denial
  of educational opportunities.
- Review subgroup performance, false positives, false negatives,
  and calibration before any real-world deployment.
- Synthetic intervention records do not establish causal effects.

## 7. Dataset Limitations

All records in the current core dataset are synthetic.
No real-world accuracy, causal impact, or school-level generalization
claim is justified by experiments on this dataset alone.
