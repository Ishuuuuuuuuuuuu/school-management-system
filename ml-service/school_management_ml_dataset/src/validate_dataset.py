from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

def main():
    students = pd.read_csv(DATA / "synthetic/students.csv")
    attendance = pd.read_csv(DATA / "synthetic/attendance_daily.csv")
    exams = pd.read_csv(DATA / "synthetic/examinations.csv")
    outcomes = pd.read_csv(DATA / "synthetic/dropout_outcomes.csv")

    assert students.student_id.is_unique
    assert len(students) == 50_000
    assert set(attendance.student_id).issubset(set(students.student_id))
    assert set(exams.student_id).issubset(set(students.student_id))
    assert set(outcomes.dropout_within_90d.unique()).issubset({0, 1})
    assert attendance.status.isin(["PRESENT", "ABSENT", "LATE"]).all()
    assert exams.marks_obtained.between(0, 100).all()
    assert (students.data_origin == "SYNTHETIC").all()
    print("Validation passed. Reminder: synthetic data only; no real-world performance claim.")

if __name__ == "__main__":
    main()
