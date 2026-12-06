
"""
===========================================================
PROJECT: PROCRASTINATIONSENSE
MODULE: FEATURE ENGINEERING
PHASE: 3

Purpose:
Generate student-assessment-level behavioural features
from the Open University Learning Analytics Dataset (OULAD).

Prediction unit:
One enrolled student + one assessment.

Prediction horizon:
7 days before the assessment deadline.

Hardware:
CPU-based processing with chunked VLE loading.

IMPORTANT:
Future submission information and assessment scores are
kept separately from predictive features.
===========================================================
"""

import pandas as pd

from collections import defaultdict
from config import PROCESSED_DATA_DIR, REPORTS_DIR


# ===========================================================
# 1. CONFIGURATION
# ===========================================================

CHUNK_SIZE = 250_000

PREDICTION_HORIZON_DAYS = 7

FEATURES_DIR = REPORTS_DIR.parent / "features"

FEATURES_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

VLE_FILE = PROCESSED_DATA_DIR / "studentVle.csv"

ASSESSMENT_FILE = PROCESSED_DATA_DIR / "assessments.csv"

STUDENT_INFO_FILE = PROCESSED_DATA_DIR / "studentInfo.csv"

STUDENT_ASSESSMENT_FILE = (
    PROCESSED_DATA_DIR / "studentAssessment.csv"
)

REGISTRATION_FILE = (
    PROCESSED_DATA_DIR / "studentRegistration.csv"
)

OUTPUT_FILE = (
    FEATURES_DIR / "student_assessment_features.csv"
)

REPORT_FILE = (
    REPORTS_DIR / "feature_engineering_report.txt"
)

report = []


# ===========================================================
# 2. REPORTING FUNCTION
# ===========================================================

def log(message):

    print(message)
    report.append(str(message))


# ===========================================================
# 3. VALIDATE INPUT FILES
# ===========================================================

def validate_files():

    log("\nVALIDATING PROCESSED DATASETS")

    required_files = [
        VLE_FILE,
        ASSESSMENT_FILE,
        STUDENT_INFO_FILE,
        STUDENT_ASSESSMENT_FILE,
        REGISTRATION_FILE
    ]

    for file_path in required_files:

        if not file_path.exists():

            raise FileNotFoundError(
                f"Required file not found: {file_path}"
            )

        log(f"[FOUND] {file_path.name}")


# ===========================================================
# 4. LOAD ASSESSMENTS
# ===========================================================

def load_assessments():

    log("\nLOADING ASSESSMENT INFORMATION")

    assessments = pd.read_csv(ASSESSMENT_FILE)

    assessments["date"] = pd.to_numeric(
        assessments["date"],
        errors="coerce"
    )

    assessments["id_assessment"] = pd.to_numeric(
        assessments["id_assessment"],
        errors="coerce"
    )

    assessments["weight"] = pd.to_numeric(
        assessments["weight"],
        errors="coerce"
    )

    original_count = len(assessments)

    # Assessments without deadlines cannot be used
    # for deadline-relative prediction.

    assessments = assessments.dropna(
        subset=[
            "id_assessment",
            "date",
            "code_module",
            "code_presentation"
        ]
    ).copy()

    assessments["id_assessment"] = (
        assessments["id_assessment"].astype("int64")
    )

    assessments["prediction_cutoff"] = (
        assessments["date"] - PREDICTION_HORIZON_DAYS
    )

    if assessments["id_assessment"].duplicated().any():

        raise ValueError(
            "Duplicate assessment IDs detected."
        )

    log(f"Original assessments: {original_count:,}")

    log(f"Valid dated assessments: {len(assessments):,}")

    log(
        f"Excluded assessments without valid deadlines: "
        f"{original_count - len(assessments):,}"
    )

    log(
        f"Prediction horizon: "
        f"{PREDICTION_HORIZON_DAYS} days"
    )

    return assessments


# ===========================================================
# 5. LOAD STUDENT INFORMATION
# ===========================================================

def load_student_information():

    log("\nLOADING STUDENT INFORMATION")

    students = pd.read_csv(
        STUDENT_INFO_FILE,
        na_values=["?"]
    )

    students["id_student"] = pd.to_numeric(
        students["id_student"],
        errors="coerce"
    )

    students = students.dropna(
        subset=[
            "id_student",
            "code_module",
            "code_presentation"
        ]
    ).copy()

    students["id_student"] = (
        students["id_student"].astype("int64")
    )

    if students.duplicated(
        subset=[
            "id_student",
            "code_module",
            "code_presentation"
        ]
    ).any():

        raise ValueError(
            "Duplicate student-course enrollment records found."
        )

    # Final result is deliberately excluded.
    # It is an outcome, not a valid pre-assessment predictor.

    student_columns = [
        "id_student",
        "code_module",
        "code_presentation",
        "gender",
        "region",
        "highest_education",
        "imd_band",
        "age_band",
        "num_of_prev_attempts",
        "studied_credits",
        "disability"
    ]

    students = students[student_columns]

    log(f"Student enrollment records: {len(students):,}")

    return students


# ===========================================================
# 6. LOAD REGISTRATION INFORMATION
# ===========================================================

def load_registration():

    log("\nLOADING REGISTRATION INFORMATION")

    registration = pd.read_csv(
        REGISTRATION_FILE,
        na_values=["?"]
    )

    registration["id_student"] = pd.to_numeric(
        registration["id_student"],
        errors="coerce"
    )

    registration["date_registration"] = pd.to_numeric(
        registration["date_registration"],
        errors="coerce"
    )

    registration = registration.dropna(
        subset=[
            "id_student",
            "code_module",
            "code_presentation"
        ]
    ).copy()

    registration["id_student"] = (
        registration["id_student"].astype("int64")
    )

    registration = registration[
        [
            "id_student",
            "code_module",
            "code_presentation",
            "date_registration"
        ]
    ]

    if registration.duplicated(
        subset=[
            "id_student",
            "code_module",
            "code_presentation"
        ]
    ).any():

        raise ValueError(
            "Duplicate registration records detected."
        )

    log(f"Registration records: {len(registration):,}")

    return registration


# ===========================================================
# 7. PREPARE ASSESSMENT GROUPS
# ===========================================================

def prepare_assessment_groups(assessments):

    groups = defaultdict(list)

    for row in assessments.itertuples(index=False):

        key = (
            row.code_module,
            row.code_presentation
        )

        groups[key].append({

            "id_assessment": int(row.id_assessment),

            "deadline": float(row.date),

            "cutoff": float(row.prediction_cutoff)

        })

    log(
        f"Course-presentation groups: {len(groups):,}"
    )

    return groups


# ===========================================================
# 8. PROCESS LARGE VLE DATASET
# ===========================================================

def process_vle_data(assessment_groups):

    log("\nPROCESSING STUDENT VLE DATA")

    log(f"Chunk size: {CHUNK_SIZE:,}")

    # Key:
    # (assessment_id, student_id)
    #
    # Values:
    # total clicks
    # first activity day
    # last activity day
    # clicks in last 7 days
    # clicks in last 14 days
    # clicks in last 30 days

    accumulators = {}

    total_rows = 0
    total_chunks = 0

    for chunk in pd.read_csv(
        VLE_FILE,
        chunksize=CHUNK_SIZE
    ):

        total_chunks += 1

        total_rows += len(chunk)

        chunk["date"] = pd.to_numeric(
            chunk["date"],
            errors="coerce"
        )

        chunk["sum_click"] = pd.to_numeric(
            chunk["sum_click"],
            errors="coerce"
        )

        chunk = chunk.dropna(
            subset=[
                "code_module",
                "code_presentation",
                "id_student",
                "date",
                "sum_click"
            ]
        )

        if chunk.empty:
            continue

        # Aggregate all resource clicks by student and day.
        # This prevents resource-level rows from being
        # mistaken for separate active days.

        daily = (
            chunk.groupby(
                [
                    "code_module",
                    "code_presentation",
                    "id_student",
                    "date"
                ],
                as_index=False
            )["sum_click"]
            .sum()
        )

        # Process only course-presentation groups
        # available in the current chunk.

        for key, course_data in daily.groupby(
            [
                "code_module",
                "code_presentation"
            ],
            sort=False
        ):

            assessments = assessment_groups.get(
                key,
                []
            )

            if not assessments:
                continue

            for assessment in assessments:

                assessment_id = assessment["id_assessment"]

                cutoff = assessment["cutoff"]

                # Exclude all activity after prediction cutoff.

                before_cutoff = course_data[
                    course_data["date"] <= cutoff
                ]

                if before_cutoff.empty:
                    continue

                grouped = before_cutoff.groupby(
                    "id_student"
                )

                features = grouped["sum_click"].sum().to_frame(
                    "total_clicks_before_cutoff"
                )

                features["first_activity_day"] = (
                    grouped["date"].min()
                )

                features["last_activity_day"] = (
                    grouped["date"].max()
                )

                # -----------------------------------------
                # Last 7 days before prediction cutoff
                # -----------------------------------------

                last_7 = before_cutoff[
                    before_cutoff["date"] > cutoff - 7
                ]

                clicks_7 = (
                    last_7.groupby("id_student")["sum_click"]
                    .sum()
                )

                features["clicks_last_7_days"] = (
                    clicks_7.reindex(
                        features.index,
                        fill_value=0
                    )
                )

                # -----------------------------------------
                # Last 14 days
                # -----------------------------------------

                last_14 = before_cutoff[
                    before_cutoff["date"] > cutoff - 14
                ]

                clicks_14 = (
                    last_14.groupby("id_student")["sum_click"]
                    .sum()
                )

                features["clicks_last_14_days"] = (
                    clicks_14.reindex(
                        features.index,
                        fill_value=0
                    )
                )

                # -----------------------------------------
                # Last 30 days
                # -----------------------------------------

                last_30 = before_cutoff[
                    before_cutoff["date"] > cutoff - 30
                ]

                clicks_30 = (
                    last_30.groupby("id_student")["sum_click"]
                    .sum()
                )

                features["clicks_last_30_days"] = (
                    clicks_30.reindex(
                        features.index,
                        fill_value=0
                    )
                )

                # -----------------------------------------
                # Merge partial results across chunks
                # -----------------------------------------

                for student_id, row in features.iterrows():

                    student_id = int(student_id)

                    pair = (
                        assessment_id,
                        student_id
                    )

                    if pair not in accumulators:

                        accumulators[pair] = [

                            0.0,
                            float("inf"),
                            float("-inf"),
                            0.0,
                            0.0,
                            0.0

                        ]

                    values = accumulators[pair]

                    values[0] += float(
                        row["total_clicks_before_cutoff"]
                    )

                    values[1] = min(
                        values[1],
                        float(row["first_activity_day"])
                    )

                    values[2] = max(
                        values[2],
                        float(row["last_activity_day"])
                    )

                    values[3] += float(
                        row["clicks_last_7_days"]
                    )

                    values[4] += float(
                        row["clicks_last_14_days"]
                    )

                    values[5] += float(
                        row["clicks_last_30_days"]
                    )

        print(
            f"Chunk {total_chunks} processed | "
            f"VLE rows: {total_rows:,} | "
            f"Unique student-assessment pairs: "
            f"{len(accumulators):,}"
        )

    log(f"\nTotal VLE records processed: {total_rows:,}")

    log(f"Total chunks processed: {total_chunks:,}")

    log(
        f"Unique activity pairs: "
        f"{len(accumulators):,}"
    )

    return accumulators


# ===========================================================
# 9. CONVERT ACTIVITY AGGREGATES TO DATAFRAME
# ===========================================================

def create_activity_dataframe(accumulators):

    log("\nCREATING STUDENT ACTIVITY FEATURES")

    records = []

    for (assessment_id, student_id), values in (
        accumulators.items()
    ):

        records.append({

            "id_assessment": assessment_id,

            "id_student": student_id,

            "total_clicks_before_cutoff": values[0],

            "first_activity_day": values[1],

            "last_activity_day": values[2],

            "clicks_last_7_days": values[3],

            "clicks_last_14_days": values[4],

            "clicks_last_30_days": values[5]

        })

    columns = [
        "id_assessment",
        "id_student",
        "total_clicks_before_cutoff",
        "first_activity_day",
        "last_activity_day",
        "clicks_last_7_days",
        "clicks_last_14_days",
        "clicks_last_30_days"
    ]

    activity = pd.DataFrame(
        records,
        columns=columns
    )

    log(
        f"Activity feature records: {len(activity):,}"
    )

    return activity


# ===========================================================
# 10. BUILD STUDENT-ASSESSMENT BASE TABLE
# ===========================================================

def build_base_table(
    students,
    assessments,
    registration
):

    log("\nBUILDING STUDENT-ASSESSMENT BASE TABLE")

    # Each enrolled student is paired with every
    # assessment belonging to their module/presentation.

    base = students.merge(
        assessments[
            [
                "id_assessment",
                "code_module",
                "code_presentation",
                "assessment_type",
                "date",
                "weight",
                "prediction_cutoff"
            ]
        ],
        on=[
            "code_module",
            "code_presentation"
        ],
        how="inner"
    )

    log(
        f"Enrolled student-assessment pairs: "
        f"{len(base):,}"
    )

    base = base.merge(
        registration,
        on=[
            "id_student",
            "code_module",
            "code_presentation"
        ],
        how="left",
        validate="many_to_one"
    )

    # Registration timing available at prediction time.

    base["days_enrolled_at_cutoff"] = (
        base["prediction_cutoff"]
        - base["date_registration"]
    )

    return base


# ===========================================================
# 11. LOAD SUBMISSION OUTCOMES
# ===========================================================

def load_submission_outcomes():

    log("\nLOADING ASSESSMENT OUTCOMES")

    submissions = pd.read_csv(
        STUDENT_ASSESSMENT_FILE,
        na_values=["?"]
    )

    numeric_columns = [
        "id_assessment",
        "id_student",
        "date_submitted",
        "is_banked",
        "score"
    ]

    for column in numeric_columns:

        submissions[column] = pd.to_numeric(
            submissions[column],
            errors="coerce"
        )

    submissions = submissions.dropna(
        subset=[
            "id_assessment",
            "id_student"
        ]
    ).copy()

    submissions["id_assessment"] = (
        submissions["id_assessment"].astype("int64")
    )

    submissions["id_student"] = (
        submissions["id_student"].astype("int64")
    )

    if submissions.duplicated(
        subset=[
            "id_assessment",
            "id_student"
        ]
    ).any():

        raise ValueError(
            "Duplicate student-assessment submissions found."
        )

    submissions = submissions.rename(
        columns={

            "date_submitted": "target_date_submitted",

            "score": "target_score",

            "is_banked": "target_is_banked"

        }
    )

    log(
        f"Submission records: {len(submissions):,}"
    )

    return submissions


# ===========================================================
# 12. ADD ACTIVITY AND OUTCOME INFORMATION
# ===========================================================

def integrate_features(
    base,
    activity,
    submissions
):

    log("\nINTEGRATING FEATURES")

    dataset = base.merge(
        activity,
        on=[
            "id_assessment",
            "id_student"
        ],
        how="left",
        validate="one_to_one"
    )

    dataset = dataset.merge(
        submissions,
        on=[
            "id_assessment",
            "id_student"
        ],
        how="left",
        validate="one_to_one",
        indicator="_submission_merge"
    )

    # Distinguish no activity from unknown activity.
    # No recorded activity is represented by zero clicks.

    click_columns = [
        "total_clicks_before_cutoff",
        "clicks_last_7_days",
        "clicks_last_14_days",
        "clicks_last_30_days"
    ]

    for column in click_columns:

        dataset[column] = (
            dataset[column].fillna(0)
        )

    dataset["has_vle_activity_before_cutoff"] = (
        dataset["first_activity_day"].notna()
    )

    # Days since last observed activity.
    # Remains NaN if no activity was observed.

    dataset["days_since_last_activity"] = (
        dataset["prediction_cutoff"]
        - dataset["last_activity_day"]
    )

    dataset["activity_span_days"] = (
        dataset["last_activity_day"]
        - dataset["first_activity_day"]
    )

    # Average clicks over the observed calendar span.
    # This is NOT average clicks per active day.

    dataset["average_clicks_per_calendar_day"] = (
        dataset["total_clicks_before_cutoff"]
        / (
            dataset["activity_span_days"] + 1
        )
    )

    dataset.loc[
        ~dataset["has_vle_activity_before_cutoff"],
        "average_clicks_per_calendar_day"
    ] = 0

    # Proportion of clicks concentrated near cutoff.

    dataset["recent_click_ratio_7_days"] = (
        dataset["clicks_last_7_days"]
        / dataset["total_clicks_before_cutoff"].replace(
            0,
            pd.NA
        )
    )

    dataset["recent_click_ratio_30_days"] = (
        dataset["clicks_last_30_days"]
        / dataset["total_clicks_before_cutoff"].replace(
            0,
            pd.NA
        )
    )

    dataset[
        [
            "recent_click_ratio_7_days",
            "recent_click_ratio_30_days"
        ]
    ] = dataset[
        [
            "recent_click_ratio_7_days",
            "recent_click_ratio_30_days"
        ]
    ].fillna(0)

    # ---------------------------------------------
    # OUTCOME FIELDS
    # ---------------------------------------------

    dataset["target_has_submission"] = (
        dataset["_submission_merge"] == "both"
    )

    dataset["target_submission_delay_days"] = (
        dataset["target_date_submitted"]
        - dataset["date"]
    )

    dataset["target_is_late_submission"] = pd.Series(
        pd.NA,
        index=dataset.index,
        dtype="boolean"
    )

    valid_submission = (
        dataset["target_has_submission"]
        & dataset["target_date_submitted"].notna()
    )

    dataset.loc[
        valid_submission,
        "target_is_late_submission"
    ] = (
        dataset.loc[
            valid_submission,
            "target_submission_delay_days"
        ] > 0
    )

    dataset = dataset.drop(
        columns=["_submission_merge"]
    )

    log(
        f"Integrated student-assessment records: "
        f"{len(dataset):,}"
    )

    return dataset


# ===========================================================
# 13. VALIDATE FINAL FEATURES
# ===========================================================

def validate_features(dataset):

    log("\nVALIDATING FINAL FEATURE DATASET")

    if dataset.duplicated(
        subset=[
            "id_student",
            "id_assessment"
        ]
    ).any():

        raise ValueError(
            "Duplicate student-assessment pairs found."
        )

    log("Duplicate student-assessment pairs: 0")

    log(
        "Students without recorded submissions: "
        f"{(~dataset['target_has_submission']).sum():,}"
    )

    log(
        "Students with no observed VLE activity: "
        f"{(~dataset['has_vle_activity_before_cutoff']).sum():,}"
    )

    log(
        "Missing assessment scores: "
        f"{dataset['target_score'].isna().sum():,}"
    )

    log(
        "Missing recent activity dates are preserved."
    )

    # Confirm that no activity occurs after cutoff.

    invalid_timing = (
        dataset["last_activity_day"].notna()
        &
        (
            dataset["last_activity_day"]
            > dataset["prediction_cutoff"]
        )
    )

    if invalid_timing.any():

        raise ValueError(
            "Future activity leakage detected!"
        )

    log("Prediction cutoff validation: PASSED")

    log(
        f"Total final records: {len(dataset):,}"
    )


# ===========================================================
# 14. SAVE FINAL DATASET
# ===========================================================

def save_feature_dataset(dataset):

    log("\nSAVING FEATURE DATASET")

    dataset.to_csv(
        OUTPUT_FILE,
        index=False
    )

    log(f"Saved: {OUTPUT_FILE}")

    log(
        f"Total columns: {len(dataset.columns)}"
    )


# ===========================================================
# 15. SAVE REPORT
# ===========================================================

def save_report():

    log("\n" + "=" * 60)

    log("FEATURE ENGINEERING REPORT")

    log("=" * 60)

    with open(
        REPORT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("\n".join(report))

    print("\nReport saved:")
    print(REPORT_FILE)


# ===========================================================
# 16. MAIN EXECUTION
# ===========================================================

def main():

    print("\n" + "=" * 65)

    print("PROCRASTINATIONSENSE")

    print("PHASE 3: FEATURE ENGINEERING")

    print("=" * 65)

    validate_files()

    assessments = load_assessments()

    students = load_student_information()

    registration = load_registration()

    assessment_groups = prepare_assessment_groups(
        assessments
    )

    # Process large interaction dataset.

    accumulators = process_vle_data(
        assessment_groups
    )

    activity = create_activity_dataframe(
        accumulators
    )

    # Build all enrolled student-assessment pairs.

    base = build_base_table(
        students,
        assessments,
        registration
    )

    submissions = load_submission_outcomes()

    # Integrate predictive and outcome fields.

    dataset = integrate_features(
        base,
        activity,
        submissions
    )

    validate_features(dataset)

    save_feature_dataset(dataset)

    save_report()

    print("\n" + "=" * 65)

    print("FEATURE ENGINEERING COMPLETED SUCCESSFULLY!")

    print("=" * 65)

    print("\nGenerated files:")

    print(
        "1. outputs/features/"
        "student_assessment_features.csv"
    )

    print(
        "2. outputs/reports/"
        "feature_engineering_report.txt"
    )

    print(
        f"\nTotal records generated: {len(dataset):,}"
    )


if __name__ == "__main__":

    main()
