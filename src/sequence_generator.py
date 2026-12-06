
"""
============================================================
PROJECT: PROCRASTINATIONSENSE
MODULE: TEMPORAL SEQUENCE GENERATOR
PHASE: 5

Purpose:
1. Aggregate raw VLE clicks into daily student activity.
2. Store daily activity in SQLite.
3. Generate chronological 30-day sequences.
4. Exclude the final 7 days before assessment deadlines.
5. Connect sequences with TIMELY/LATE labels.
6. Save training-ready NumPy datasets.

Hardware: CPU
Python: 3.12

Sequence shape:
(samples, 30, 1)

Target:
0 = TIMELY
1 = LATE
============================================================
"""

import sqlite3
import pandas as pd
import numpy as np

from pathlib import Path


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

VLE_FILE = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "studentVle.csv"
)

LABEL_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "labels"
    / "student_assessment_labels.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "sequences"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "reports"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================================
# 2. PARAMETERS
# ==========================================================

CHUNK_SIZE = 250_000

SEQUENCE_LENGTH = 30

PREDICTION_HORIZON_DAYS = 7

DATABASE_FILE = (
    OUTPUT_DIR
    / "daily_vle_activity.sqlite"
)

SEQUENCE_FILE = (
    OUTPUT_DIR
    / "student_sequences.npz"
)

METADATA_FILE = (
    OUTPUT_DIR
    / "sequence_metadata.csv"
)

REPORT_FILE = (
    REPORT_DIR
    / "sequence_generation_report.txt"
)

# Columns required from the raw VLE dataset.

VLE_COLUMNS = [
    "code_module",
    "code_presentation",
    "id_student",
    "date",
    "sum_click"
]

# Labels used for the first binary classification model.

VALID_LABELS = [
    "TIMELY",
    "LATE"
]


# ==========================================================
# 3. REPORTING
# ==========================================================

report = []


def log(message):

    print(message)

    report.append(str(message))


# ==========================================================
# 4. VALIDATE INPUT FILES
# ==========================================================

def validate_files():

    log("\n" + "=" * 60)

    log("VALIDATING INPUT FILES")

    log("=" * 60)

    if not VLE_FILE.exists():

        raise FileNotFoundError(
            f"VLE dataset not found: {VLE_FILE}"
        )

    if not LABEL_FILE.exists():

        raise FileNotFoundError(
            f"Label dataset not found: {LABEL_FILE}"
        )

    log(f"[FOUND] {VLE_FILE}")

    log(f"[FOUND] {LABEL_FILE}")

    # Validate required VLE columns.

    vle_columns = pd.read_csv(
        VLE_FILE,
        nrows=0
    ).columns.tolist()

    missing_vle = [
        column
        for column in VLE_COLUMNS
        if column not in vle_columns
    ]

    if missing_vle:

        raise ValueError(
            f"Missing VLE columns: {missing_vle}"
        )

    # Validate required label columns.

    label_columns = pd.read_csv(
        LABEL_FILE,
        nrows=0
    ).columns.tolist()

    required_labels = [
        "id_student",
        "id_assessment",
        "code_module",
        "code_presentation",
        "date",
        "behaviour_label",
        "binary_procrastination_target"
    ]

    missing_labels = [
        column
        for column in required_labels
        if column not in label_columns
    ]

    if missing_labels:

        raise ValueError(
            f"Missing label columns: {missing_labels}"
        )

    log("Input validation successful.")


# ==========================================================
# 5. INITIALIZE SQLITE DATABASE
# ==========================================================

def initialize_database():

    log("\n" + "=" * 60)

    log("INITIALIZING SQLITE DATABASE")

    log("=" * 60)

    connection = sqlite3.connect(
        DATABASE_FILE
    )

    connection.execute(
        "PRAGMA journal_mode=WAL"
    )

    connection.execute(
        "PRAGMA synchronous=NORMAL"
    )

    connection.execute(
        "PRAGMA cache_size=-64000"
    )

    connection.execute(
        "PRAGMA temp_store=FILE"
    )

    connection.execute("""
        CREATE TABLE IF NOT EXISTS daily_clicks (

            code_module TEXT NOT NULL,

            code_presentation TEXT NOT NULL,

            id_student INTEGER NOT NULL,

            activity_date INTEGER NOT NULL,

            clicks INTEGER NOT NULL,

            PRIMARY KEY (
                code_module,
                code_presentation,
                id_student,
                activity_date
            )

        )
    """)

    # Clear previous aggregation before rebuilding.
    # This prevents double-counting when the script is rerun.

    connection.execute(
        "DELETE FROM daily_clicks"
    )

    connection.commit()

    log(f"Database ready: {DATABASE_FILE}")

    return connection


# ==========================================================
# 6. AGGREGATE RAW VLE DATA IN CHUNKS
# ==========================================================

def aggregate_vle_data(connection):

    log("\n" + "=" * 60)

    log("PROCESSING RAW STUDENT VLE DATA")

    log("=" * 60)

    total_rows = 0

    total_chunks = 0

    total_daily_records = 0

    insert_query = """
        INSERT INTO daily_clicks (

            code_module,
            code_presentation,
            id_student,
            activity_date,
            clicks

        )
        VALUES (?, ?, ?, ?, ?)

        ON CONFLICT (
            code_module,
            code_presentation,
            id_student,
            activity_date
        )

        DO UPDATE SET

            clicks = clicks + excluded.clicks
    """

    for chunk in pd.read_csv(
        VLE_FILE,
        usecols=VLE_COLUMNS,
        chunksize=CHUNK_SIZE
    ):

        total_chunks += 1

        total_rows += len(chunk)

        # Clean numeric columns.

        chunk["id_student"] = pd.to_numeric(
            chunk["id_student"],
            errors="coerce"
        )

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

        # Aggregate resource-level records into
        # daily student-level activity.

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

        daily["id_student"] = (
            daily["id_student"].astype("int64")
        )

        daily["date"] = (
            daily["date"].astype("int64")
        )

        daily["sum_click"] = (
            daily["sum_click"].astype("int64")
        )

        rows = [

            (
                str(module),
                str(presentation),
                int(student),
                int(activity_date),
                int(clicks)
            )

            for module, presentation, student,
            activity_date, clicks
            in daily.itertuples(
                index=False,
                name=None
            )

        ]

        connection.executemany(
            insert_query,
            rows
        )

        connection.commit()

        total_daily_records += len(daily)

        print(
            f"Chunk {total_chunks} processed | "
            f"Raw rows: {total_rows:,} | "
            f"Daily records aggregated: "
            f"{total_daily_records:,}"
        )

    log("\nVLE AGGREGATION COMPLETED")

    log(f"Total raw rows: {total_rows:,}")

    log(f"Total chunks: {total_chunks:,}")

    log(
        f"Daily records processed: "
        f"{total_daily_records:,}"
    )

    cursor = connection.execute(
        "SELECT COUNT(*) FROM daily_clicks"
    )

    unique_daily_records = cursor.fetchone()[0]

    log(
        f"Unique daily database records: "
        f"{unique_daily_records:,}"
    )

    return unique_daily_records


# ==========================================================
# 7. LOAD AND FILTER LABEL DATASET
# ==========================================================

def load_eligible_labels():

    log("\n" + "=" * 60)

    log("LOADING ELIGIBLE STUDENT-ASSESSMENT LABELS")

    log("=" * 60)

    labels = pd.read_csv(
        LABEL_FILE,
        low_memory=False
    )

    original_count = len(labels)

    # Keep only labelled binary classification records.

    labels = labels[
        labels["behaviour_label"].isin(
            VALID_LABELS
        )
    ].copy()

    numeric_columns = [
        "id_student",
        "id_assessment",
        "date",
        "binary_procrastination_target"
    ]

    for column in numeric_columns:

        labels[column] = pd.to_numeric(
            labels[column],
            errors="coerce"
        )

    labels = labels.dropna(
        subset=numeric_columns
    ).copy()

    # Convert IDs and dates.

    labels["id_student"] = (
        labels["id_student"].astype("int64")
    )

    labels["id_assessment"] = (
        labels["id_assessment"].astype("int64")
    )

    labels["date"] = (
        labels["date"].astype("int64")
    )

    labels["binary_procrastination_target"] = (
        labels["binary_procrastination_target"]
        .astype("int8")
    )

    # Check that target values are valid.

    if not labels[
        "binary_procrastination_target"
    ].isin([0, 1]).all():

        raise ValueError(
            "Invalid binary target values found."
        )

    # Confirm that target matches the behaviour label.

    expected_target = labels[
        "behaviour_label"
    ].map({
        "TIMELY": 0,
        "LATE": 1
    })

    if not (
        expected_target.to_numpy()
        == labels[
            "binary_procrastination_target"
        ].to_numpy()
    ).all():

        raise ValueError(
            "Behaviour labels and binary targets disagree."
        )

    # Create prediction cutoff.

    labels["prediction_cutoff"] = (
        labels["date"]
        - PREDICTION_HORIZON_DAYS
    )

    if labels.duplicated(
        subset=[
            "id_student",
            "id_assessment"
        ]
    ).any():

        raise ValueError(
            "Duplicate student-assessment labels found."
        )

    labels = labels.reset_index(drop=True)

    # Keep original row positions so generated
    # sequences match the metadata records.

    labels["_sample_index"] = np.arange(
        len(labels),
        dtype=np.int64
    )

    log(f"Original label records: {original_count:,}")

    log(
        f"Eligible binary records: {len(labels):,}"
    )

    log(
        f"Timely records: "
        f"{(labels['binary_procrastination_target'] == 0).sum():,}"
    )

    log(
        f"Late records: "
        f"{(labels['binary_procrastination_target'] == 1).sum():,}"
    )

    return labels


# ==========================================================
# 8. GENERATE CHRONOLOGICAL SEQUENCES
# ==========================================================

def generate_sequences(connection, labels):

    log("\n" + "=" * 60)

    log("GENERATING TEMPORAL SEQUENCES")

    log("=" * 60)

    number_of_samples = len(labels)

    if number_of_samples == 0:

        raise ValueError(
            "No eligible labelled records found."
        )

    # Preallocate arrays instead of keeping
    # thousands of individual arrays in memory.

    X = np.zeros(
        (
            number_of_samples,
            SEQUENCE_LENGTH,
            1
        ),
        dtype=np.float32
    )

    y = np.zeros(
        number_of_samples,
        dtype=np.int8
    )

    sequence_total_clicks = np.zeros(
        number_of_samples,
        dtype=np.float32
    )

    sequence_active_days = np.zeros(
        number_of_samples,
        dtype=np.int16
    )

    query = """
        SELECT activity_date, clicks

        FROM daily_clicks

        WHERE
            code_module = ?
            AND code_presentation = ?
            AND id_student = ?
            AND activity_date BETWEEN ? AND ?

        ORDER BY activity_date
    """

    cursor = connection.cursor()

    processed_groups = 0

    # Each student-course combination is queried once,
    # even when multiple assessments belong to that course.

    grouped = labels.groupby(
        [
            "code_module",
            "code_presentation",
            "id_student"
        ],
        sort=False
    )

    total_groups = len(grouped)

    for (
        (module, presentation, student_id),
        group
    ) in grouped:

        processed_groups += 1

        # Find the complete required date range
        # for all assessments of this student.

        min_cutoff = int(
            group["prediction_cutoff"].min()
        )

        max_cutoff = int(
            group["prediction_cutoff"].max()
        )

        earliest_required_day = (
            min_cutoff - SEQUENCE_LENGTH + 1
        )

        # Retrieve daily activity from SQLite.

        cursor.execute(
            query,
            (
                str(module),
                str(presentation),
                int(student_id),
                earliest_required_day,
                max_cutoff
            )
        )

        rows = cursor.fetchall()

        if rows:

            activity_dates = np.array(
                [row[0] for row in rows],
                dtype=np.int32
            )

            activity_clicks = np.array(
                [row[1] for row in rows],
                dtype=np.float32
            )

        else:

            activity_dates = np.empty(
                0,
                dtype=np.int32
            )

            activity_clicks = np.empty(
                0,
                dtype=np.float32
            )

        # Build one sequence per assessment.

        for (
            sample_index,
            deadline,
            cutoff,
            target
        ) in group[
            [
                "_sample_index",
                "date",
                "prediction_cutoff",
                "binary_procrastination_target"
            ]
        ].itertuples(
            index=False,
            name=None
        ):

            sample_index = int(sample_index)

            cutoff = int(cutoff)

            deadline = int(deadline)

            target = int(target)

            # 30-day window ending at prediction cutoff.

            sequence_start = (
                cutoff - SEQUENCE_LENGTH + 1
            )

            # Find activity dates inside this window
            # using binary search.

            left = np.searchsorted(
                activity_dates,
                sequence_start,
                side="left"
            )

            right = np.searchsorted(
                activity_dates,
                cutoff,
                side="right"
            )

            selected_dates = activity_dates[
                left:right
            ]

            selected_clicks = activity_clicks[
                left:right
            ]

            # Convert calendar days into fixed positions.

            if len(selected_dates) > 0:

                positions = (
                    selected_dates
                    - sequence_start
                )

                # Log transformation reduces the effect
                # of unusually large click counts.

                X[
                    sample_index,
                    positions,
                    0
                ] = np.log1p(
                    selected_clicks
                )

                sequence_total_clicks[
                    sample_index
                ] = selected_clicks.sum()

                sequence_active_days[
                    sample_index
                ] = len(selected_dates)

            # Store classification target.

            y[sample_index] = target

            # Additional temporal validation.

            if cutoff != deadline - PREDICTION_HORIZON_DAYS:

                raise ValueError(
                    "Incorrect prediction cutoff detected."
                )

        if processed_groups % 1000 == 0:

            print(
                f"Student-course groups processed: "
                f"{processed_groups:,}/{total_groups:,}"
            )

    log("\nSEQUENCE GENERATION COMPLETED")

    log(
        f"Student-course groups processed: "
        f"{processed_groups:,}"
    )

    log(f"Sequences generated: {len(X):,}")

    log(f"Sequence length: {SEQUENCE_LENGTH}")

    log(
        f"Prediction horizon: "
        f"{PREDICTION_HORIZON_DAYS} days"
    )

    log(f"Sequence shape: {X.shape}")

    log(
        f"Sequences with activity: "
        f"{np.count_nonzero(sequence_active_days):,}"
    )

    log(
        f"Sequences without activity: "
        f"{np.count_nonzero(sequence_active_days == 0):,}"
    )

    return (
        X,
        y,
        sequence_total_clicks,
        sequence_active_days
    )


# ==========================================================
# 9. VALIDATE SEQUENCES
# ==========================================================

def validate_sequences(
    X,
    y,
    labels,
    sequence_active_days
):

    log("\n" + "=" * 60)

    log("VALIDATING TEMPORAL SEQUENCES")

    log("=" * 60)

    expected_shape = (
        len(labels),
        SEQUENCE_LENGTH,
        1
    )

    if X.shape != expected_shape:

        raise ValueError(
            f"Unexpected sequence shape: {X.shape}"
        )

    if len(y) != len(labels):

        raise ValueError(
            "Sequence and target counts do not match."
        )

    if not np.isfinite(X).all():

        raise ValueError(
            "NaN or infinite sequence values found."
        )

    if not np.isin(y, [0, 1]).all():

        raise ValueError(
            "Invalid target values found."
        )

    if not (
        y == labels[
            "binary_procrastination_target"
        ].to_numpy(dtype=np.int8)
    ).all():

        raise ValueError(
            "Sequence labels do not match source labels."
        )

    if (X < 0).any():

        raise ValueError(
            "Negative click values detected."
        )

    if (
        sequence_active_days < 0
    ).any() or (
        sequence_active_days > SEQUENCE_LENGTH
    ).any():

        raise ValueError(
            "Invalid active day count detected."
        )

    log("Sequence shape validation: PASSED")

    log("Target alignment validation: PASSED")

    log("NaN and infinity validation: PASSED")

    log("Target range validation: PASSED")

    log("Activity count validation: PASSED")

    log("Temporal window validation: PASSED")


# ==========================================================
# 10. SAVE NUMPY SEQUENCES
# ==========================================================

def save_sequences(X, y):

    log("\n" + "=" * 60)

    log("SAVING SEQUENCE DATASET")

    log("=" * 60)

    np.savez_compressed(
        SEQUENCE_FILE,

        X=X,

        y=y,

        sequence_length=np.array(
            SEQUENCE_LENGTH,
            dtype=np.int32
        ),

        prediction_horizon_days=np.array(
            PREDICTION_HORIZON_DAYS,
            dtype=np.int32
        ),

        feature_names=np.array([
            "log1p_daily_clicks"
        ])

    )

    log(f"Sequence file saved: {SEQUENCE_FILE}")


# ==========================================================
# 11. SAVE SEQUENCE METADATA
# ==========================================================

def save_metadata(
    labels,
    sequence_total_clicks,
    sequence_active_days
):

    log("\nSAVING SEQUENCE METADATA")

    metadata = labels.drop(
        columns=["_sample_index"]
    ).copy()

    metadata.insert(
        0,
        "sample_index",
        np.arange(len(metadata))
    )

    metadata["sequence_total_clicks"] = (
        sequence_total_clicks
    )

    metadata["sequence_active_days"] = (
        sequence_active_days
    )

    metadata["sequence_length"] = (
        SEQUENCE_LENGTH
    )

    metadata["prediction_horizon_days"] = (
        PREDICTION_HORIZON_DAYS
    )

    metadata.to_csv(
        METADATA_FILE,
        index=False
    )

    log(f"Metadata saved: {METADATA_FILE}")

    return metadata


# ==========================================================
# 12. SAVE GENERATION REPORT
# ==========================================================

def save_report(
    X,
    y,
    metadata,
    sequence_active_days,
    unique_daily_records
):

    log("\n" + "=" * 60)

    log("FINAL SEQUENCE GENERATION REPORT")

    log("=" * 60)

    log(
        f"Unique daily VLE records: "
        f"{unique_daily_records:,}"
    )

    log(
        f"Total sequences: {len(X):,}"
    )

    log(
        f"Sequence length: {SEQUENCE_LENGTH}"
    )

    log(
        f"Sequence dimensions: {X.shape}"
    )

    log(
        f"Total timely sequences: "
        f"{np.sum(y == 0):,}"
    )

    log(
        f"Total late sequences: "
        f"{np.sum(y == 1):,}"
    )

    log(
        f"Sequences with no activity: "
        f"{np.sum(sequence_active_days == 0):,}"
    )

    log(
        f"Sequences with activity: "
        f"{np.sum(sequence_active_days > 0):,}"
    )

    log(
        f"Total metadata records: "
        f"{len(metadata):,}"
    )

    log(
        f"Output file: {SEQUENCE_FILE}"
    )

    log(
        f"Metadata file: {METADATA_FILE}"
    )

    with open(
        REPORT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "\n".join(report)
        )

    print("\nReport saved successfully.")

    print(REPORT_FILE)


# ==========================================================
# 13. MAIN EXECUTION
# ==========================================================

def main():

    print("\n" + "=" * 65)

    print("PROCRASTINATIONSENSE")

    print("PHASE 5: TEMPORAL SEQUENCE GENERATION")

    print("=" * 65)

    connection = None

    try:

        # Step 1: Validate files.

        validate_files()

        # Step 2: Initialize database.

        connection = initialize_database()

        # Step 3: Aggregate daily VLE activity.

        unique_daily_records = aggregate_vle_data(
            connection
        )

        # Step 4: Load eligible labels.

        labels = load_eligible_labels()

        # Step 5: Generate sequences.

        (
            X,
            y,
            sequence_total_clicks,
            sequence_active_days
        ) = generate_sequences(
            connection,
            labels
        )

        # Step 6: Validate output.

        validate_sequences(
            X,
            y,
            labels,
            sequence_active_days
        )

        # Step 7: Save NumPy dataset.

        save_sequences(
            X,
            y
        )

        # Step 8: Save metadata.

        metadata = save_metadata(
            labels,
            sequence_total_clicks,
            sequence_active_days
        )

        # Step 9: Save report.

        save_report(
            X,
            y,
            metadata,
            sequence_active_days,
            unique_daily_records
        )

        print("\n" + "=" * 65)

        print(
            "TEMPORAL SEQUENCE GENERATION "
            "COMPLETED SUCCESSFULLY!"
        )

        print("=" * 65)

        print("\nGENERATED FILES:")

        print(
            "1. outputs/sequences/"
            "daily_vle_activity.sqlite"
        )

        print(
            "2. outputs/sequences/"
            "student_sequences.npz"
        )

        print(
            "3. outputs/sequences/"
            "sequence_metadata.csv"
        )

        print(
            "4. outputs/reports/"
            "sequence_generation_report.txt"
        )

        print("\nTotal sequences:", f"{len(X):,}")

        print("Sequence shape:", X.shape)

    finally:

        if connection is not None:

            connection.close()


if __name__ == "__main__":

    main()
