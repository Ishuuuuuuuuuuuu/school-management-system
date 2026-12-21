# School Management System — ML Dataset Pack

Version: 1.0.0  
Generated: 2026-12-21  
Synthetic cohort: 50,000 fictional students  
Random seed: 20261221

## Important: what this package is and is not

This is a **combined-data development pack**. It contains a reproducible synthetic school dataset and documented public-dataset source references/adaptation guidance. Kaggle datasets are **not bundled or redistributed**: download them directly from Kaggle and check each dataset's current license and terms.

All synthetic rows are fictional. They are useful for developing ingestion, schemas, feature engineering, model training code, API integration, dashboards, and tests. They do **not** demonstrate real-world accuracy, causal effects, or generalization to actual schools.

## Contents

- `data/synthetic/`: generated source-like tables for 50,000 fictional students.
- `data/training_ready/`: task-specific feature tables with labels/targets.
- `schemas/`: JSON Schema definitions and data dictionary.
- `provenance/`: dataset manifest, source register, checksums.
- `src/`: starter Python loading, validation, and baseline training scripts.
- `docs/`: data plan, leakage rules, and Kaggle import instructions.

## Synthetic tables

| File | Grain | Rows (approx.) | Purpose |
|---|---|---:|---|
| students.csv | one row/student | 50,000 | Student profile and static attributes |
| attendance_daily.csv | one row/student/school day | 1,500,000 | 30-day attendance panel |
| examinations.csv | one row/student/term/subject | 750,000 | Three terms × five subjects |
| enrollment_history.csv | school/year/grade | 540 | Enrollment forecasting |
| dropout_outcomes.csv | one row/student | 50,000 | Synthetic 90-day outcome label |
| interventions.csv | one row/intervention | variable | Intervention workflow testing |

## Training-ready files

- `dropout_risk_training.csv`: student-level classification features and `dropout_within_90d` target.
- `attendance_prediction_training.csv`: daily rows with prior 10-day attendance rate and `target_present`.
- `enrollment_forecasting_training.csv`: school-grade-year observations; forecast `enrolled_students`.
- `performance_prediction_training.csv`: exam-level regression rows; predict `marks_obtained`.

## Correct use of public Kaggle data

See `provenance/public_dataset_sources.csv` and `docs/KAGGLE_IMPORT_GUIDE.md`. The Kaggle sources are separate external benchmarks, not a common population. Do not concatenate or join them to synthetic data as if student IDs referred to the same people.

## Quick start

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src/validate_dataset.py
python src/train_baselines.py --task dropout
```

For reproducible experiments, record dataset version, source/license, split dates, feature list, random seed, model version, and metrics.
