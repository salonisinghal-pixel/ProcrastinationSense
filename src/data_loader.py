
"""
ProcrastinationSense
Module: Data Loader

Loads and inspects the OULAD dataset.
Large studentVle.csv is processed in chunks
to reduce memory consumption.
"""

import pandas as pd

from collections import Counter
from pathlib import Path

from config import RAW_DATA_DIR, REPORTS_DIR


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

CHUNK_SIZE = 500_000

DATASET_FILES = {
    "assessments": "assessments.csv",
    "courses": "courses.csv",
    "studentAssessment": "studentAssessment.csv",
    "studentInfo": "studentInfo.csv",
    "studentRegistration": "studentRegistration.csv",
    "studentVle": "studentVle.csv",
    "vle": "vle.csv"
}


# --------------------------------------------------
# CHECK DATASET FILES
# --------------------------------------------------

def validate_dataset():

    print("\nChecking OULAD dataset files...")

    missing_files = []

    for name, filename in DATASET_FILES.items():

        file_path = RAW_DATA_DIR / filename

        if file_path.exists():
            size_mb = file_path.stat().st_size / (1024 * 1024)

            print(
                f"[FOUND] {filename} "
                f"({size_mb:.2f} MB)"
            )

        else:
            print(f"[MISSING] {filename}")
            missing_files.append(filename)

    if missing_files:
        raise FileNotFoundError(
            f"Missing dataset files: {missing_files}"
        )

    print("\nAll seven dataset files are available!")


# --------------------------------------------------
# LOAD SMALL DATASETS
# --------------------------------------------------

def load_small_dataset(dataset_name):

    filename = DATASET_FILES[dataset_name]

    file_path = RAW_DATA_DIR / filename

    print(f"\nLoading {filename}...")

    dataframe = pd.read_csv(file_path)

    print("Rows:", len(dataframe))
    print("Columns:", len(dataframe.columns))

    return dataframe


# --------------------------------------------------
# INSPECT SMALL DATASETS
# --------------------------------------------------

def inspect_small_dataset(dataset_name):

    dataframe = load_small_dataset(dataset_name)

    missing_values = dataframe.isnull().sum()

    duplicate_count = dataframe.duplicated().sum()

    report = []

    report.append(f"\nDATASET: {dataset_name}")
    report.append("-" * 50)

    report.append(f"Rows: {len(dataframe)}")
    report.append(f"Columns: {len(dataframe.columns)}")

    report.append(
        f"Duplicate rows: {duplicate_count}"
    )

    report.append("\nColumn Names:")

    for column in dataframe.columns:

        report.append(
            f"  - {column} ({dataframe[column].dtype})"
        )

    report.append("\nMissing Values:")

    for column, count in missing_values.items():

        report.append(
            f"  {column}: {count}"
        )

    report.append("\nFirst Five Records:")

    report.append(
        dataframe.head().to_string(index=False)
    )

    return report


# --------------------------------------------------
# PROCESS LARGE STUDENT VLE DATASET
# --------------------------------------------------

def inspect_student_vle():

    filename = DATASET_FILES["studentVle"]

    file_path = RAW_DATA_DIR / filename

    print("\nProcessing large studentVle.csv...")
    print("Using chunk size:", CHUNK_SIZE)

    total_rows = 0

    missing_values = Counter()

    columns = None

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            file_path,
            chunksize=CHUNK_SIZE
        ),
        start=1
    ):

        total_rows += len(chunk)

        if columns is None:
            columns = list(chunk.columns)

        chunk_missing = chunk.isnull().sum()

        for column, count in chunk_missing.items():

            missing_values[column] += int(count)

        print(
            f"Processed chunk {chunk_number} | "
            f"Rows processed: {total_rows:,}"
        )

    report = []

    report.append("\nDATASET: studentVle")
    report.append("-" * 50)

    report.append(f"Total rows: {total_rows:,}")

    report.append(
        f"Total columns: {len(columns)}"
    )

    report.append("\nColumn Names:")

    for column in columns:

        report.append(f"  - {column}")

    report.append("\nMissing Values:")

    for column in columns:

        report.append(
            f"  {column}: {missing_values[column]}"
        )

    report.append(
        "\nNote: Duplicate detection is not performed "
        "for this large dataset in this initial scan."
    )

    return report


# --------------------------------------------------
# GENERATE DATASET INSPECTION REPORT
# --------------------------------------------------

def save_report(report_lines):

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = (
        REPORTS_DIR / "dataset_inspection_report.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "\n".join(report_lines)
        )

    print("\nInspection report saved successfully!")

    print("Report location:", report_path)


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

def main():

    print("=" * 60)
    print("PROCRASTINATIONSENSE - DATA LOADER")
    print("=" * 60)

    validate_dataset()

    report_lines = []

    small_datasets = [
        "assessments",
        "courses",
        "studentAssessment",
        "studentInfo",
        "studentRegistration",
        "vle"
    ]

    for dataset_name in small_datasets:

        dataset_report = inspect_small_dataset(
            dataset_name
        )

        report_lines.extend(dataset_report)

    large_dataset_report = inspect_student_vle()

    report_lines.extend(large_dataset_report)

    save_report(report_lines)

    print("\n" + "=" * 60)
    print("DATASET INSPECTION COMPLETED!")
    print("=" * 60)


if __name__ == "__main__":
    main()
