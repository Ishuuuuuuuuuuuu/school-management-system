# Dropout Target and Prediction Cutoff Audit

## 1. Dataset Integrity

- Student records: 50,000
- Outcome records: 50,000
- Duplicate student IDs in students.csv: 0
- Duplicate student IDs in dropout_outcomes.csv: 0
- Student and outcome records: one-to-one match
- Data origin: SYNTHETIC

## 2. Target Distribution

| Target | Records | Percentage |
|---|---:|---:|
| 0 - No recorded positive outcome | 45,278 | 90.56% |
| 1 - Positive outcome | 4,722 | 9.44% |
| Total | 50,000 | 100% |

Target: `dropout_within_90d`

Outcome definition:
`SYNTHETIC_WITHDRAWAL_WITHOUT_TRANSFER`

## 3. Outcome Observation Date

All 50,000 outcome records have:

`outcome_observed_date = 2026-12-01`

This confirms the recorded observation date but does not independently establish the target index date or the target-generation horizon.

## 4. Working Prediction Assumption

- Prediction cutoff: 2 September 2026
- Prediction window: 3 September to 1 December 2026
- Intended horizon: 90 days

These dates are working assumptions supplied by the project manager. They have not been independently verified from the dataset.

## 5. Unresolved Temporal Questions

1. Exact target index date: not documented.
2. Exact target-generation logic: not verified.
3. Meaning of the 90-day target horizon: not independently verified.
4. `support_index` creation/update date: unavailable.
5. Whether `support_index` uses information after the assumed cutoff: unknown.

## 6. Modeling Implications

- Attendance and 2026 examination features remain excluded.
- `support_index` must be evaluated separately because its temporal validity is unknown.
- Results using `support_index` are provisional.
- The assumed prediction cutoff and target horizon must be disclosed in all reports.
- No real-world performance or generalization claims can be made from this synthetic dataset.

## 7. Required Confirmation

The dataset creator or project manager should confirm the target index date, target-generation logic, and temporal availability of `support_index` before the experiment is described as a verified 90-day prediction task.

## 8. Conclusion

The dataset passes the basic student/outcome integrity checks. However, the temporal definition of the target and the availability of `support_index` remain unresolved. Further model experiments may proceed as exploratory synthetic-data experiments, with these limitations explicitly reported.
