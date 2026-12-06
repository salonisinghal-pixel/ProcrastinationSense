
"""
ProcrastinationSense
Phase 3: Data Cleaning and Preprocessing

Cleans the original OULAD datasets while preserving
meaningful missing values and original raw files.
"""

import pandas as pd

from config import RAW_DATA_DIR, PROCESSED_DATA_DIR, REPORTS_DIR


# ==================================================
# CONFIGURATION
# ==================================================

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

# Columns that should be numeric
NUMERIC_COLUMNS = {
    "assessments": ["id_assessment", "date", "weight"],

    "courses": ["module_presentation_length"],

    "studentAssessment": [
        "id_assessment",
        "id_student",
        "date_submitted",
        "is_banked",
        "score"
    ],

    "studentInfo": [
        "id_student",
        "num_of_prev_attempts",
        "studied_credits"
    ],

    "studentRegistration": [
        "id_student",
        "date_registration",
        "date_unregistration"
    ],

    "vle": [
        "id_site",
        "week_from",
        "week_to"
    ],

    "studentVle": [
        "id_student",
        "id_site",
        "date",
        "sum_click"
    ]
}

PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

report = []


# ==================================================
# REPORT HELPER
# ==================================================

def log(message):

    print(message)
    report.append(str(message))


# ==================================================
# VALIDATE FILES
# ==================================================

def validate_files():

    log("\nChecking original OULAD files...")

    for name, filename in DATASET_FILES.items():

        file_path = RAW_DATA_DIR / filename

        if not file_path.exists():

            raise FileNotFoundError(
                f"Dataset not found: {file_path}"
            )

        log(f"[FOUND] {filename}")

    log("\nAll seven original datasets found.")


# ==================================================
# LOAD DATASET
# ==================================================

def load_dataset(name):

    filename = DATASET_FILES[name]

    file_path = RAW_DATA_DIR / filename

    dataframe = pd.read_csv(
        file_path,
        na_values=["?"],
        low_memory=False
    )

    return dataframe


# ==================================================
# CORRECT DATA TYPES
# ==================================================

def convert_numeric_columns(dataframe, dataset_name):

    columns = NUMERIC_COLUMNS.get(
        dataset_name, []
    )

    for column in columns:

        if column in dataframe.columns:

            dataframe[column] = pd.to_numeric(
                dataframe[column],
                errors="coerce"
            )

    return dataframe


# ==================================================
# INSPECT DATA QUALITY
# ==================================================

def inspect_dataframe(dataframe, dataset_name):

    missing_values = dataframe.isnull().sum()

    duplicate_count = dataframe.duplicated().sum()

    log(f"\nDataset: {dataset_name}")

    log(f"Rows: {len(dataframe):,}")

    log(f"Columns: {len(dataframe.columns)}")

    log(f"Duplicate rows: {duplicate_count:,}")

    log(
        f"Total missing values: "
        f"{missing_values.sum():,}"
    )

    for column, count in missing_values.items():

        if count > 0:

            log(
                f"  {column}: {count:,} missing"
            )


# ==================================================
# PROCESS SMALL DATASETS
# ==================================================

def process_small_dataset(dataset_name):

    log("\n" + "=" * 55)

    log(f"PROCESSING: {dataset_name}")

    log("=" * 55)

    dataframe = load_dataset(dataset_name)

    dataframe = convert_numeric_columns(
        dataframe,
        dataset_name
    )

    inspect_dataframe(
        dataframe,
        dataset_name
    )

    # Do not automatically delete duplicate rows.
    # Report them for later investigation.

    output_path = (
        PROCESSED_DATA_DIR /
        DATASET_FILES[dataset_name]
    )

    dataframe.to_csv(
        output_path,
        index=False
    )

    log(f"Saved cleaned dataset: {output_path}")

    return dataframe


# ==================================================
# PROCESS LARGE STUDENT VLE DATASET
# ==================================================

def process_student_vle():

    log("\n" + "=" * 55)

    log("PROCESSING LARGE STUDENT VLE DATASET")

    log("=" * 55)

    input_path = (
        RAW_DATA_DIR /
        DATASET_FILES["studentVle"]
    )

    output_path = (
        PROCESSED_DATA_DIR /
        DATASET_FILES["studentVle"]
    )

    total_rows = 0

    missing_values = {}

    first_chunk = True

    for chunk_number, chunk in enumerate(

        pd.read_csv(
            input_path,
            chunksize=CHUNK_SIZE,
            na_values=["?"]
        ),

        start=1
    ):

        chunk = convert_numeric_columns(
            chunk,
            "studentVle"
        )

        total_rows += len(chunk)

        # Count missing values in every chunk
        chunk_missing = chunk.isnull().sum()

        for column, count in chunk_missing.items():

            missing_values[column] = (
                missing_values.get(column, 0)
                + int(count)
            )

        # Save first chunk with header
        # Append subsequent chunks without header

        chunk.to_csv(
            output_path,
            mode="w" if first_chunk else "a",
            header=first_chunk,
            index=False
        )

        first_chunk = False

        print(
            f"Chunk {chunk_number} processed | "
            f"Total rows: {total_rows:,}"
        )

    log(f"\nTotal processed rows: {total_rows:,}")

    log("\nStudentVle missing values:")

    for column, count in missing_values.items():

        log(f"{column}: {count:,}")

    log(f"\nSaved cleaned dataset: {output_path}")


# ==================================================
# SAVE PREPROCESSING REPORT
# ==================================================

def save_report():

    report_path = (
        REPORTS_DIR /
        "preprocessing_report.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("\n".join(report))

    print("\nPreprocessing report saved:")
    print(report_path)


# ==================================================
# MAIN EXECUTION
# ==================================================

def main():

    print("=" * 60)

    print("PROCRASTINATIONSENSE")

    print("PHASE 3: DATA PREPROCESSING")

    print("=" * 60)

    validate_files()

    small_datasets = [
        "assessments",
        "courses",
        "studentAssessment",
        "studentInfo",
        "studentRegistration",
        "vle"
    ]

    for dataset_name in small_datasets:

        process_small_dataset(dataset_name)

    process_student_vle()

    save_report()

    print("\n" + "=" * 60)

    print("DATA PREPROCESSING COMPLETED!")

    print("=" * 60)

    print("\nProcessed files saved in:")

    print(PROCESSED_DATA_DIR)

    print("\nRaw datasets remain unchanged.")


if __name__ == "__main__":

    main()
