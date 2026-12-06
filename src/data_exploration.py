
"""
ProcrastinationSense
Module: Exploratory Data Analysis (EDA)

Explores the original OULAD dataset.
Handles '?' as missing values.
Processes studentVle.csv in chunks.
Generates graphs and an EDA report.
"""

import pandas as pd
import matplotlib.pyplot as plt

from collections import Counter
from config import RAW_DATA_DIR, GRAPHS_DIR, REPORTS_DIR


# ==================================================
# CONFIGURATION
# ==================================================

CHUNK_SIZE = 500_000

FILES = {
    "assessments": "assessments.csv",
    "courses": "courses.csv",
    "studentAssessment": "studentAssessment.csv",
    "studentInfo": "studentInfo.csv",
    "studentRegistration": "studentRegistration.csv",
    "vle": "vle.csv",
    "studentVle": "studentVle.csv"
}

GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

report = []


# ==================================================
# HELPER FUNCTIONS
# ==================================================

def log(message):

    print(message)
    report.append(str(message))


def load_dataset(name):

    path = RAW_DATA_DIR / FILES[name]

    if not path.exists():
        raise FileNotFoundError(path)

    return pd.read_csv(
        path,
        na_values=["?"]
    )


def save_graph(filename):

    plt.tight_layout()

    plt.savefig(
        GRAPHS_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    log(f"Graph saved: {filename}")


# ==================================================
# 1. DATA QUALITY ANALYSIS
# ==================================================

def analyze_data_quality():

    log("\n" + "=" * 55)
    log("1. DATA QUALITY ANALYSIS")
    log("=" * 55)

    datasets = [
        "assessments",
        "courses",
        "studentAssessment",
        "studentInfo",
        "studentRegistration",
        "vle"
    ]

    for name in datasets:

        df = load_dataset(name)

        log(f"\nDataset: {name}")
        log(f"Rows: {len(df):,}")
        log(f"Columns: {len(df.columns)}")

        missing = df.isnull().sum()

        log(f"Total missing values: {missing.sum():,}")
        log(f"Duplicate rows: {df.duplicated().sum():,}")

        for column, count in missing.items():

            if count > 0:

                log(f"  {column}: {count:,} missing")


# ==================================================
# 2. STUDENT OUTCOME ANALYSIS
# ==================================================

def analyze_student_outcomes():

    log("\n" + "=" * 55)
    log("2. STUDENT OUTCOME ANALYSIS")
    log("=" * 55)

    df = load_dataset("studentInfo")

    result_counts = df["final_result"].value_counts(
        dropna=False
    )

    log("\nFinal Result Distribution:")

    for result, count in result_counts.items():

        log(f"{result}: {count:,}")

    plt.figure(figsize=(9, 5))

    result_counts.plot(
        kind="bar",
        rot=30
    )

    plt.title("Distribution of Student Final Results")
    plt.xlabel("Final Result")
    plt.ylabel("Number of Students")

    save_graph("student_outcomes.png")


# ==================================================
# 3. ASSESSMENT ANALYSIS
# ==================================================

def analyze_assessments():

    log("\n" + "=" * 55)
    log("3. ASSESSMENT ANALYSIS")
    log("=" * 55)

    assessments = load_dataset("assessments")

    assessments["date"] = pd.to_numeric(
        assessments["date"],
        errors="coerce"
    )

    assessment_types = (
        assessments["assessment_type"].value_counts()
    )

    log("\nAssessment Types:")

    for name, count in assessment_types.items():

        log(f"{name}: {count}")

    plt.figure(figsize=(8, 5))

    assessment_types.plot(
        kind="bar",
        rot=0
    )

    plt.title("Assessment Types Distribution")
    plt.xlabel("Assessment Type")
    plt.ylabel("Number of Assessments")

    save_graph("assessment_types.png")

    plt.figure(figsize=(9, 5))

    assessments["date"].dropna().plot(
        kind="hist",
        bins=20
    )

    plt.title("Assessment Deadline Distribution")
    plt.xlabel("Days from Course Start")
    plt.ylabel("Number of Assessments")

    save_graph("assessment_deadlines.png")


# ==================================================
# 4. STUDENT ASSESSMENT SCORE ANALYSIS
# ==================================================

def analyze_student_scores():

    log("\n" + "=" * 55)
    log("4. STUDENT ASSESSMENT SCORE ANALYSIS")
    log("=" * 55)

    df = load_dataset("studentAssessment")

    df["score"] = pd.to_numeric(
        df["score"],
        errors="coerce"
    )

    log(f"Valid scores: {df['score'].notna().sum():,}")
    log(f"Missing scores: {df['score'].isna().sum():,}")

    log(f"Average score: {df['score'].mean():.2f}")
    log(f"Median score: {df['score'].median():.2f}")

    plt.figure(figsize=(9, 5))

    df["score"].dropna().plot(
        kind="hist",
        bins=30
    )

    plt.title("Distribution of Student Assessment Scores")
    plt.xlabel("Assessment Score")
    plt.ylabel("Frequency")

    save_graph("assessment_score_distribution.png")


# ==================================================
# 5. REGISTRATION ANALYSIS
# ==================================================

def analyze_registration():

    log("\n" + "=" * 55)
    log("5. STUDENT REGISTRATION ANALYSIS")
    log("=" * 55)

    df = load_dataset("studentRegistration")

    df["date_registration"] = pd.to_numeric(
        df["date_registration"],
        errors="coerce"
    )

    df["date_unregistration"] = pd.to_numeric(
        df["date_unregistration"],
        errors="coerce"
    )

    missing_unregistration = (
        df["date_unregistration"].isna().sum()
    )

    log(
        f"Students without recorded unregistration: "
        f"{missing_unregistration:,}"
    )

    log(
        f"Students with recorded unregistration: "
        f"{df['date_unregistration'].notna().sum():,}"
    )

    plt.figure(figsize=(9, 5))

    df["date_registration"].dropna().plot(
        kind="hist",
        bins=30
    )

    plt.title("Student Registration Timeline")
    plt.xlabel("Days from Course Start")
    plt.ylabel("Number of Registrations")

    save_graph("registration_distribution.png")


# ==================================================
# 6. VLE RESOURCE ANALYSIS
# ==================================================

def analyze_vle_resources():

    log("\n" + "=" * 55)
    log("6. VLE RESOURCE ANALYSIS")
    log("=" * 55)

    df = load_dataset("vle")

    activity_counts = (
        df["activity_type"].value_counts().head(10)
    )

    log("\nTop VLE Activity Types:")

    for activity, count in activity_counts.items():

        log(f"{activity}: {count:,}")

    plt.figure(figsize=(10, 6))

    activity_counts.plot(
        kind="bar",
        rot=45
    )

    plt.title("Top 10 VLE Activity Types")
    plt.xlabel("Activity Type")
    plt.ylabel("Number of Resources")

    save_graph("vle_activity_types.png")


# ==================================================
# 7. LARGE STUDENT VLE INTERACTION ANALYSIS
# ==================================================

def analyze_student_vle():

    log("\n" + "=" * 55)
    log("7. STUDENT VLE INTERACTION ANALYSIS")
    log("=" * 55)

    path = RAW_DATA_DIR / FILES["studentVle"]

    total_rows = 0
    total_clicks = 0

    daily_clicks = Counter()

    print("\nReading studentVle.csv in chunks...")

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            path,
            chunksize=CHUNK_SIZE,
            na_values=["?"]
        ),
        start=1
    ):

        chunk["sum_click"] = pd.to_numeric(
            chunk["sum_click"],
            errors="coerce"
        )

        chunk["date"] = pd.to_numeric(
            chunk["date"],
            errors="coerce"
        )

        total_rows += len(chunk)

        total_clicks += int(
            chunk["sum_click"].fillna(0).sum()
        )

        daily = (
            chunk.groupby("date")["sum_click"]
            .sum()
        )

        for date, clicks in daily.items():

            if pd.notna(date):

                daily_clicks[int(date)] += int(clicks)

        print(
            f"Chunk {chunk_number}: "
            f"{total_rows:,} rows processed"
        )

    log(f"\nTotal VLE records: {total_rows:,}")
    log(f"Total student clicks: {total_clicks:,}")

    daily_df = pd.DataFrame(
        sorted(daily_clicks.items()),
        columns=["date", "total_clicks"]
    )

    daily_df.to_csv(
        REPORTS_DIR / "daily_vle_clicks.csv",
        index=False
    )

    plt.figure(figsize=(12, 5))

    plt.plot(
        daily_df["date"],
        daily_df["total_clicks"]
    )

    plt.title("Daily Student VLE Interaction Trends")
    plt.xlabel("Days from Course Start")
    plt.ylabel("Total Student Clicks")

    save_graph("daily_vle_interactions.png")


# ==================================================
# 8. SAVE EDA REPORT
# ==================================================

def save_eda_report():

    report_path = (
        REPORTS_DIR / "eda_report.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("\n".join(report))

    print("\nEDA report saved:", report_path)


# ==================================================
# MAIN FUNCTION
# ==================================================

def main():

    print("=" * 60)
    print("PROCRASTINATIONSENSE - EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    analyze_data_quality()

    analyze_student_outcomes()

    analyze_assessments()

    analyze_student_scores()

    analyze_registration()

    analyze_vle_resources()

    analyze_student_vle()

    save_eda_report()

    print("\n" + "=" * 60)
    print("EXPLORATORY DATA ANALYSIS COMPLETED!")
    print("=" * 60)

    print("\nGenerated files:")
    print("1. outputs/reports/eda_report.txt")
    print("2. outputs/reports/daily_vle_clicks.csv")
    print("3. outputs/graphs/")

if __name__ == "__main__":
    main()
