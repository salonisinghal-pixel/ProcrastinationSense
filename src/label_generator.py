
"""
============================================================
PROJECT: PROCRASTINATIONSENSE
MODULE: LABEL GENERATOR
PHASE: 4

Purpose:
Generate behavioural labels for student-assessment records.

Labels:
1. TIMELY
2. LATE
3. NO_SUBMISSION
4. UNKNOWN

Binary target:
0 = Timely
1 = Late

No submission and unknown dates are excluded from
the initial binary classification experiment.

Hardware: CPU
Python: 3.12
============================================================
"""

import pandas as pd

from pathlib import Path
from config import REPORTS_DIR


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

FEATURE_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "features"
    / "student_assessment_features.csv"
)

LABELS_DIR = REPORTS_DIR.parent / "labels"

LABELS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

REPORTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

LABEL_OUTPUT = (
    LABELS_DIR
    / "student_assessment_labels.csv"
)

LABELED_DATASET_OUTPUT = (
    LABELS_DIR
    / "student_assessment_labeled_dataset.csv"
)

REPORT_OUTPUT = (
    REPORTS_DIR
    / "label_generation_report.txt"
)


# ==========================================================
# 2. REPORTING
# ==========================================================

report = []


def log(message):

    print(message)

    report.append(str(message))


# ==========================================================
# 3. VALIDATE INPUT
# ==========================================================

def validate_input():

    log("\n" + "=" * 60)

    log("VALIDATING FEATURE DATASET")

    log("=" * 60)

    if not FEATURE_FILE.exists():

        raise FileNotFoundError(
            f"Feature dataset not found: {FEATURE_FILE}"
        )

    log(f"[FOUND] {FEATURE_FILE}")

    required_columns = [

        "id_student",
        "id_assessment",
        "code_module",
        "code_presentation",
        "assessment_type",
        "date",
        "target_date_submitted",
        "target_has_submission",
        "target_score",
        "target_is_banked"

    ]

    # Read only the header first.

    available_columns = pd.read_csv(
        FEATURE_FILE,
        nrows=0
    ).columns.tolist()

    missing_columns = [
        column
        for column in required_columns
        if column not in available_columns
    ]

    if missing_columns:

        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing_columns)
        )

    log("All required columns are available.")

    return True


# ==========================================================
# 4. LOAD FEATURE DATASET
# ==========================================================

def load_dataset():

    log("\n" + "=" * 60)

    log("LOADING FEATURE DATASET")

    log("=" * 60)

    dataset = pd.read_csv(
        FEATURE_FILE,
        low_memory=False
    )

    log(
        f"Total records loaded: {len(dataset):,}"
    )

    log(
        f"Total columns loaded: {len(dataset.columns)}"
    )

    if dataset.empty:

        raise ValueError(
            "Feature dataset is empty."
        )

    return dataset


# ==========================================================
# 5. CLEAN AND VALIDATE TARGET COLUMNS
# ==========================================================

def prepare_target_columns(dataset):

    log("\nPREPARING TARGET COLUMNS")

    numeric_columns = [
        "id_student",
        "id_assessment",
        "date",
        "target_date_submitted",
        "target_score"
    ]

    for column in numeric_columns:

        dataset[column] = pd.to_numeric(
            dataset[column],
            errors="coerce"
        )

    # Convert submission indicator safely.

    submission_status = (
        dataset["target_has_submission"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    status_mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False
    }

    dataset["target_has_submission"] = (
        submission_status.map(status_mapping)
        .astype("boolean")
    )

    if dataset["target_has_submission"].isna().any():

        raise ValueError(
            "Invalid or missing submission indicators found."
        )

    if dataset["date"].isna().any():

        raise ValueError(
            "Assessment deadline contains missing values."
        )

    if dataset["id_student"].isna().any():

        raise ValueError(
            "Student IDs contain missing values."
        )

    if dataset["id_assessment"].isna().any():

        raise ValueError(
            "Assessment IDs contain missing values."
        )

    dataset["id_student"] = (
        dataset["id_student"].astype("int64")
    )

    dataset["id_assessment"] = (
        dataset["id_assessment"].astype("int64")
    )

    log("Target columns prepared successfully.")

    return dataset


# ==========================================================
# 6. GENERATE FOUR BEHAVIOURAL LABELS
# ==========================================================

def generate_labels(dataset):

    log("\n" + "=" * 60)

    log("GENERATING BEHAVIOURAL LABELS")

    log("=" * 60)

    dataset = dataset.copy()

    dataset["behaviour_label"] = "UNKNOWN"

    has_submission = (
        dataset["target_has_submission"]
    )

    has_submission_date = (
        dataset["target_date_submitted"].notna()
    )

    # ------------------------------------------------------
    # CATEGORY 1: NO SUBMISSION
    # ------------------------------------------------------

    no_submission = ~has_submission

    dataset.loc[
        no_submission,
        "behaviour_label"
    ] = "NO_SUBMISSION"

    # ------------------------------------------------------
    # CATEGORY 2: UNKNOWN SUBMISSION DATE
    # ------------------------------------------------------

    unknown_date = (
        has_submission
        & ~has_submission_date
    )

    dataset.loc[
        unknown_date,
        "behaviour_label"
    ] = "UNKNOWN"

    # ------------------------------------------------------
    # CATEGORY 3: TIMELY SUBMISSION
    # ------------------------------------------------------

    timely = (
        has_submission
        & has_submission_date
        & (
            dataset["target_date_submitted"]
            <= dataset["date"]
        )
    )

    dataset.loc[
        timely,
        "behaviour_label"
    ] = "TIMELY"

    # ------------------------------------------------------
    # CATEGORY 4: LATE SUBMISSION
    # ------------------------------------------------------

    late = (
        has_submission
        & has_submission_date
        & (
            dataset["target_date_submitted"]
            > dataset["date"]
        )
    )

    dataset.loc[
        late,
        "behaviour_label"
    ] = "LATE"

    # ------------------------------------------------------
    # SUBMISSION DELAY
    # ------------------------------------------------------

    dataset["submission_delay_days"] = (
        dataset["target_date_submitted"]
        - dataset["date"]
    )

    # ------------------------------------------------------
    # BINARY CLASSIFICATION TARGET
    # ------------------------------------------------------

    dataset["binary_procrastination_target"] = (
        pd.Series(
            pd.NA,
            index=dataset.index,
            dtype="Int64"
        )
    )

    dataset.loc[
        timely,
        "binary_procrastination_target"
    ] = 0

    dataset.loc[
        late,
        "binary_procrastination_target"
    ] = 1

    # ------------------------------------------------------
    # MODEL ELIGIBILITY
    # ------------------------------------------------------

    dataset["binary_model_eligible"] = (
        dataset["behaviour_label"].isin(
            ["TIMELY", "LATE"]
        )
    )

    log("Behavioural labels generated.")

    return dataset


# ==========================================================
# 7. GENERATE LABEL STATISTICS
# ==========================================================

def generate_statistics(dataset):

    log("\n" + "=" * 60)

    log("BEHAVIOURAL LABEL DISTRIBUTION")

    log("=" * 60)

    distribution = (
        dataset["behaviour_label"]
        .value_counts()
    )

    total = len(dataset)

    for label in [
        "TIMELY",
        "LATE",
        "NO_SUBMISSION",
        "UNKNOWN"
    ]:

        count = int(
            distribution.get(label, 0)
        )

        percentage = (
            count / total * 100
            if total else 0
        )

        log(
            f"{label}: {count:,} "
            f"({percentage:.2f}%)"
        )

    log("\nBINARY CLASSIFICATION DISTRIBUTION")

    eligible = dataset[
        dataset["binary_model_eligible"]
    ]

    binary_distribution = (
        eligible["binary_procrastination_target"]
        .value_counts()
        .sort_index()
    )

    for target, label in [
        (0, "TIMELY"),
        (1, "LATE")
    ]:

        count = int(
            binary_distribution.get(target, 0)
        )

        percentage = (
            count / len(eligible) * 100
            if len(eligible) else 0
        )

        log(
            f"{label}: {count:,} "
            f"({percentage:.2f}%)"
        )

    log(
        f"\nBinary eligible records: "
        f"{len(eligible):,}"
    )

    log(
        f"Excluded records: "
        f"{total - len(eligible):,}"
    )

    return distribution


# ==========================================================
# 8. AUDIT SUBMISSION RECORDS
# ==========================================================

def audit_submission_records(dataset):

    log("\n" + "=" * 60)

    log("SUBMISSION DATA AUDIT")

    log("=" * 60)

    total = len(dataset)

    submitted = int(
        dataset["target_has_submission"].sum()
    )

    not_submitted = int(
        (~dataset["target_has_submission"]).sum()
    )

    submitted_without_date = int(
        (
            dataset["target_has_submission"]
            & dataset["target_date_submitted"].isna()
        ).sum()
    )

    matched_submissions = dataset[
        dataset["target_has_submission"]
    ]

    log(f"Total student-assessment pairs: {total:,}")

    log(f"Submission records matched: {submitted:,}")

    log(f"No submission records: {not_submitted:,}")

    log(
        f"Matched submissions without dates: "
        f"{submitted_without_date:,}"
    )

    log(
        f"Records with score available: "
        f"{dataset['target_score'].notna().sum():,}"
    )

    log(
        f"Records with missing score: "
        f"{dataset['target_score'].isna().sum():,}"
    )

    # Count submissions where score is missing
    # independently of submission status.

    log(
        f"Submission records with missing scores: "
        f"{matched_submissions['target_score'].isna().sum():,}"
    )


# ==========================================================
# 9. VALIDATE GENERATED LABELS
# ==========================================================

def validate_labels(dataset):

    log("\n" + "=" * 60)

    log("VALIDATING GENERATED LABELS")

    log("=" * 60)

    allowed_labels = {
        "TIMELY",
        "LATE",
        "NO_SUBMISSION",
        "UNKNOWN"
    }

    invalid_labels = (
        set(dataset["behaviour_label"].unique())
        - allowed_labels
    )

    if invalid_labels:

        raise ValueError(
            f"Unexpected labels: {invalid_labels}"
        )

    # Verify that no-submission records are not
    # accidentally assigned binary labels.

    invalid_no_submission = (
        (dataset["behaviour_label"] == "NO_SUBMISSION")
        & dataset["binary_procrastination_target"].notna()
    )

    if invalid_no_submission.any():

        raise ValueError(
            "No-submission records received binary labels."
        )

    # Verify that binary labels match behaviour labels.

    invalid_timely = (
        (dataset["behaviour_label"] == "TIMELY")
        & (
            dataset["binary_procrastination_target"] != 0
        )
    )

    invalid_late = (
        (dataset["behaviour_label"] == "LATE")
        & (
            dataset["binary_procrastination_target"] != 1
        )
    )

    if invalid_timely.any() or invalid_late.any():

        raise ValueError(
            "Binary target validation failed."
        )

    # Verify timely and late classifications.

    invalid_dates = (
        (
            dataset["behaviour_label"] == "TIMELY"
        )
        & (
            dataset["target_date_submitted"]
            > dataset["date"]
        )
    ) | (
        (
            dataset["behaviour_label"] == "LATE"
        )
        & (
            dataset["target_date_submitted"]
            <= dataset["date"]
        )
    )

    if invalid_dates.any():

        raise ValueError(
            "Submission deadline validation failed."
        )

    # Verify unique records.

    duplicates = dataset.duplicated(
        subset=[
            "id_student",
            "id_assessment"
        ]
    ).sum()

    if duplicates:

        raise ValueError(
            f"Duplicate records detected: {duplicates}"
        )

    log("Allowed labels validation: PASSED")

    log("Binary target validation: PASSED")

    log("Submission date validation: PASSED")

    log("Duplicate record validation: PASSED")

    log("Label generation validation: PASSED")


# ==========================================================
# 10. SAVE LABEL DATASET
# ==========================================================

def save_outputs(dataset):

    log("\n" + "=" * 60)

    log("SAVING GENERATED DATASETS")

    log("=" * 60)

    # ------------------------------------------------------
    # FILE 1: LABEL REFERENCE DATASET
    # ------------------------------------------------------

    label_columns = [

        "id_student",
        "id_assessment",
        "code_module",
        "code_presentation",
        "assessment_type",
        "date",
        "target_date_submitted",
        "submission_delay_days",
        "target_has_submission",
        "target_score",
        "target_is_banked",
        "behaviour_label",
        "binary_procrastination_target",
        "binary_model_eligible"

    ]

    label_dataset = dataset[
        label_columns
    ].copy()

    label_dataset.to_csv(
        LABEL_OUTPUT,
        index=False
    )

    log(f"Label dataset saved: {LABEL_OUTPUT}")

    # ------------------------------------------------------
    # FILE 2: FULL FEATURE DATASET WITH LABELS
    # ------------------------------------------------------

    dataset.to_csv(
        LABELED_DATASET_OUTPUT,
        index=False
    )

    log(
        f"Labeled feature dataset saved: "
        f"{LABELED_DATASET_OUTPUT}"
    )


# ==========================================================
# 11. SAVE REPORT
# ==========================================================

def save_report():

    with open(
        REPORT_OUTPUT,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "\n".join(report)
        )

    print("\nReport saved successfully.")

    print(REPORT_OUTPUT)


# ==========================================================
# 12. MAIN FUNCTION
# ==========================================================

def main():

    print("\n" + "=" * 65)

    print("PROCRASTINATIONSENSE")

    print("PHASE 4: PROCRASTINATION LABEL GENERATION")

    print("=" * 65)

    validate_input()

    dataset = load_dataset()

    dataset = prepare_target_columns(dataset)

    dataset = generate_labels(dataset)

    generate_statistics(dataset)

    audit_submission_records(dataset)

    validate_labels(dataset)

    save_outputs(dataset)

    save_report()

    print("\n" + "=" * 65)

    print("LABEL GENERATION COMPLETED SUCCESSFULLY!")

    print("=" * 65)

    print("\nGENERATED FILES:")

    print(
        "1. outputs/labels/"
        "student_assessment_labels.csv"
    )

    print(
        "2. outputs/labels/"
        "student_assessment_labeled_dataset.csv"
    )

    print(
        "3. outputs/reports/"
        "label_generation_report.txt"
    )

    print("\nTotal records:", f"{len(dataset):,}")

    print("\nNext Phase: Temporal Sequence Generation")


if __name__ == "__main__":

    main()
