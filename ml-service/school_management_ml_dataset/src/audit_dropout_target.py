from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

students = pd.read_csv(
    ROOT / "data" / "synthetic" / "students.csv"
)

outcomes = pd.read_csv(
    ROOT / "data" / "synthetic" / "dropout_outcomes.csv"
)

print("=" * 65)
print("DROPOUT TARGET AND CUTOFF AUDIT")
print("=" * 65)

print("\n1. Student records:", len(students))
print("2. Outcome records:", len(outcomes))

print("\n3. Duplicate student IDs")
print("Students:", students["student_id"].duplicated().sum())
print("Outcomes:", outcomes["student_id"].duplicated().sum())

print("\n4. Outcome observation dates")
print(outcomes["outcome_observed_date"].value_counts(dropna=False))

print("\n5. Outcome definitions")
print(outcomes["outcome_definition"].value_counts(dropna=False))

print("\n6. Target distribution")
print(outcomes["dropout_within_90d"].value_counts(dropna=False))

print("\n7. Target positive rate")
print(round(outcomes["dropout_within_90d"].mean(), 4))

print("\n8. Student data origin")
print(students["data_origin"].value_counts(dropna=False))

print("\n9. Outcome data origin")
print(outcomes["data_origin"].value_counts(dropna=False))

print("\n10. Temporal validity questions")
print("- Exact target index date: NOT DOCUMENTED")
print("- Exact target generation logic: NOT VERIFIED")
print("- support_index creation date: NOT AVAILABLE")
print("- 2 September cutoff: WORKING ASSUMPTION")
print("- 90-day prediction window: WORKING ASSUMPTION")

print("\nAudit completed. Synthetic data only.")
