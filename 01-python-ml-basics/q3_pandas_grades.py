"""Q3: a Pandas table of student marks with totals, percentages and letter grades."""

import pandas as pd

SUBJECTS = ["Math", "Physics", "Chemistry"]
MAX_MARKS_PER_SUBJECT = 100


def get_grade(percentage):
    """Map a percentage to a letter grade: A >= 90, B >= 75, C >= 60, D >= 50, otherwise F; None if it is missing."""
    if pd.isna(percentage):
        return None
    if percentage >= 90:
        return "A"
    if percentage >= 75:
        return "B"
    if percentage >= 60:
        return "C"
    if percentage >= 50:
        return "D"
    return "F"


def grade_table(df, subjects=SUBJECTS):
    """Return a copy of ``df`` with Total, Percentage (2 d.p.) and Grade columns added.

    A student with a missing mark gets no total or grade; counting the missing mark as zero would be wrong.
    """
    out = df.copy()
    out["Total"] = out[subjects].sum(axis=1, skipna=False)
    out["Percentage"] = (out["Total"] / (MAX_MARKS_PER_SUBJECT * len(subjects)) * 100).round(2)
    out["Grade"] = out["Percentage"].apply(get_grade)
    return out


def main():
    df = pd.DataFrame({
        "Name": ["John", "Emma", "Alice", "Bob"],
        "Math": [88, 92, 74, 61],
        "Physics": [79, 85, 90, 55],
        "Chemistry": [90, 70, 68, 49],
    })
    graded = grade_table(df)
    print("Student DataFrame:")
    print(graded)
    print("\nStudents with Percentage >= 70:")
    print(graded[graded["Percentage"] >= 70])


if __name__ == "__main__":
    main()
