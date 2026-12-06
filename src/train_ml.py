
"""
============================================================
PROJECT: PROCRASTINATIONSENSE
PHASE 6: TRADITIONAL MACHINE LEARNING

Models:
1. Logistic Regression
2. Random Forest

Input:
outputs/sequences/student_sequences.npz
outputs/sequences/sequence_metadata.csv

Target:
0 = TIMELY
1 = LATE

Split:
80% training
20% testing

Important:
Group-based splitting by student ID prevents
the same student appearing in both sets.

Hardware: CPU
Python: 3.12
============================================================
"""

import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)


# ==========================================================
# 1. PROJECT PATHS
# ==========================================================

ROOT = Path(__file__).resolve().parent.parent

SEQUENCE_FILE = (
    ROOT
    / "outputs"
    / "sequences"
    / "student_sequences.npz"
)

METADATA_FILE = (
    ROOT
    / "outputs"
    / "sequences"
    / "sequence_metadata.csv"
)

MODEL_DIR = (
    ROOT
    / "models"
    / "traditional_ml"
)

REPORT_DIR = (
    ROOT
    / "outputs"
    / "reports"
)

PREDICTION_DIR = (
    ROOT
    / "outputs"
    / "predictions"
)

for directory in [
    MODEL_DIR,
    REPORT_DIR,
    PREDICTION_DIR
]:
    directory.mkdir(
        parents=True,
        exist_ok=True
    )


# ==========================================================
# 2. CONFIGURATION
# ==========================================================

RANDOM_STATE = 42

TEST_SIZE = 0.20

MODEL_NAMES = [
    "Logistic Regression",
    "Random Forest"
]


# ==========================================================
# 3. REPORTING
# ==========================================================

report = []


def log(message):

    print(message)

    report.append(str(message))


# ==========================================================
# 4. LOAD DATASETS
# ==========================================================

def load_data():

    log("\n" + "=" * 60)

    log("LOADING SEQUENCE DATASETS")

    log("=" * 60)

    if not SEQUENCE_FILE.exists():

        raise FileNotFoundError(
            f"Sequence file not found: {SEQUENCE_FILE}"
        )

    if not METADATA_FILE.exists():

        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_FILE}"
        )

    data = np.load(
        SEQUENCE_FILE,
        allow_pickle=False
    )

    X = data["X"]

    y = data["y"]

    metadata = pd.read_csv(
        METADATA_FILE,
        low_memory=False
    )

    log(f"X shape: {X.shape}")

    log(f"y shape: {y.shape}")

    log(f"Metadata shape: {metadata.shape}")

    if X.ndim != 3:

        raise ValueError(
            "Expected a 3-dimensional sequence dataset."
        )

    if X.shape[1] != 30:

        raise ValueError(
            "Expected sequence length of 30."
        )

    if X.shape[2] != 1:

        raise ValueError(
            "Expected one input feature."
        )

    if len(X) != len(y):

        raise ValueError(
            "Sequence and target counts do not match."
        )

    if len(X) != len(metadata):

        raise ValueError(
            "Sequence and metadata counts do not match."
        )

    required_columns = [
        "id_student",
        "binary_procrastination_target",
        "sample_index"
    ]

    for column in required_columns:

        if column not in metadata.columns:

            raise ValueError(
                f"Missing metadata column: {column}"
            )

    if not np.array_equal(
        metadata["sample_index"].to_numpy(),
        np.arange(len(X))
    ):

        raise ValueError(
            "Metadata ordering does not match sequence ordering."
        )

    if not np.array_equal(
        metadata[
            "binary_procrastination_target"
        ].to_numpy(dtype=np.int8),
        y
    ):

        raise ValueError(
            "Metadata target does not match sequence target."
        )

    if not np.isfinite(X).all():

        raise ValueError(
            "Invalid sequence values detected."
        )

    log("Dataset validation: PASSED")

    return X, y, metadata


# ==========================================================
# 5. PREPARE ML FEATURES
# ==========================================================

def prepare_features(X, y):

    log("\n" + "=" * 60)

    log("PREPARING MACHINE LEARNING FEATURES")

    log("=" * 60)

    # Convert 3D sequences into 2D feature matrices.
    #
    # Original:
    # (171047, 30, 1)
    #
    # Converted:
    # (171047, 30)

    X_ml = X.reshape(
        X.shape[0],
        X.shape[1]
    ).astype(
        np.float32
    )

    y = y.astype(
        np.int8
    )

    if not np.isfinite(X_ml).all():

        raise ValueError(
            "Invalid feature values found."
        )

    log(f"ML feature shape: {X_ml.shape}")

    log(f"Target shape: {y.shape}")

    log(
        f"Timely samples: "
        f"{np.sum(y == 0):,}"
    )

    log(
        f"Late samples: "
        f"{np.sum(y == 1):,}"
    )

    return X_ml, y


# ==========================================================
# 6. STUDENT-BASED TRAIN TEST SPLIT
# ==========================================================

def split_data(X, y, metadata):

    log("\n" + "=" * 60)

    log("CREATING STUDENT-BASED TRAIN TEST SPLIT")

    log("=" * 60)

    groups = metadata[
        "id_student"
    ].to_numpy()

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    train_indices, test_indices = next(
        splitter.split(
            X,
            y,
            groups=groups
        )
    )

    X_train = X[train_indices]

    X_test = X[test_indices]

    y_train = y[train_indices]

    y_test = y[test_indices]

    train_students = set(
        groups[train_indices]
    )

    test_students = set(
        groups[test_indices]
    )

    overlap = (
        train_students
        & test_students
    )

    if overlap:

        raise ValueError(
            "Student leakage detected between train and test."
        )

    log(
        f"Training records: {len(X_train):,}"
    )

    log(
        f"Testing records: {len(X_test):,}"
    )

    log(
        f"Training students: {len(train_students):,}"
    )

    log(
        f"Testing students: {len(test_students):,}"
    )

    log(
        f"Overlapping students: {len(overlap)}"
    )

    log("Student leakage validation: PASSED")

    np.savez_compressed(
        PREDICTION_DIR / "ml_split_indices.npz",
        train_indices=train_indices,
        test_indices=test_indices
    )

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        train_indices,
        test_indices
    )


# ==========================================================
# 7. DEFINE MODELS
# ==========================================================

def create_models():

    log("\n" + "=" * 60)

    log("INITIALIZING MACHINE LEARNING MODELS")

    log("=" * 60)

    models = {

        "Logistic Regression": Pipeline([

            (
                "scaler",
                StandardScaler()
            ),

            (
                "classifier",
                LogisticRegression(

                    class_weight="balanced",

                    max_iter=500,

                    solver="lbfgs",

                    random_state=RANDOM_STATE,

                    n_jobs=-1

                )
            )

        ]),

        "Random Forest": RandomForestClassifier(

            n_estimators=120,

            max_depth=16,

            min_samples_leaf=5,

            max_features="sqrt",

            class_weight="balanced_subsample",

            random_state=RANDOM_STATE,

            n_jobs=-1

        )

    }

    for name in models:

        log(f"[READY] {name}")

    return models


# ==========================================================
# 8. EVALUATE MODEL
# ==========================================================

def evaluate_model(
    name,
    model,
    X_test,
    y_test
):

    log("\n" + "=" * 60)

    log(f"EVALUATING: {name}")

    log("=" * 60)

    predictions = model.predict(
        X_test
    )

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    results = {

        "Model": name,

        "Accuracy": float(
            accuracy_score(
                y_test,
                predictions
            )
        ),

        "Balanced Accuracy": float(
            balanced_accuracy_score(
                y_test,
                predictions
            )
        ),

        "Precision Late": float(
            precision_score(
                y_test,
                predictions,
                pos_label=1,
                zero_division=0
            )
        ),

        "Recall Late": float(
            recall_score(
                y_test,
                predictions,
                pos_label=1,
                zero_division=0
            )
        ),

        "F1 Late": float(
            f1_score(
                y_test,
                predictions,
                pos_label=1,
                zero_division=0
            )
        ),

        "ROC AUC": float(
            roc_auc_score(
                y_test,
                probabilities
            )
        ),

        "PR AUC": float(
            average_precision_score(
                y_test,
                probabilities
            )
        )

    }

    log("\nMODEL METRICS")

    for metric, value in results.items():

        if metric == "Model":
            continue

        log(
            f"{metric}: {value:.4f}"
        )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    log("\nCONFUSION MATRIX")

    log(
        str(matrix)
    )

    log("\nCLASSIFICATION REPORT")

    log(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=[
                "TIMELY",
                "LATE"
            ],
            zero_division=0
        )
    )

    return results, predictions, probabilities


# ==========================================================
# 9. TRAIN ALL MODELS
# ==========================================================

def train_models(
    models,
    X_train,
    X_test,
    y_train,
    y_test
):

    log("\n" + "=" * 60)

    log("STARTING MODEL TRAINING")

    log("=" * 60)

    all_results = []

    saved_predictions = {}

    for name, model in models.items():

        log("\n" + "-" * 60)

        log(f"TRAINING MODEL: {name}")

        log("-" * 60)

        model.fit(
            X_train,
            y_train
        )

        log(
            f"{name} training completed."
        )

        results, predictions, probabilities = (
            evaluate_model(
                name,
                model,
                X_test,
                y_test
            )
        )

        # Save trained model.

        model_filename = (
            name.lower()
            .replace(" ", "_")
            + ".joblib"
        )

        model_path = (
            MODEL_DIR
            / model_filename
        )

        joblib.dump(
            model,
            model_path
        )

        log(
            f"Model saved: {model_path}"
        )

        all_results.append(
            results
        )

        saved_predictions[name] = {

            "predictions": predictions,

            "probabilities": probabilities

        }

    return all_results, saved_predictions


# ==========================================================
# 10. SAVE PREDICTIONS
# ==========================================================

def save_predictions(
    saved_predictions,
    y_test,
    test_indices,
    metadata
):

    log("\n" + "=" * 60)

    log("SAVING MODEL PREDICTIONS")

    log("=" * 60)

    test_metadata = metadata.iloc[
        test_indices
    ].reset_index(drop=True)

    for name, output in saved_predictions.items():

        filename = (
            name.lower()
            .replace(" ", "_")
            + "_predictions.csv"
        )

        prediction_data = pd.DataFrame({

            "id_student":
                test_metadata["id_student"],

            "id_assessment":
                test_metadata["id_assessment"],

            "actual_target":
                y_test,

            "predicted_target":
                output["predictions"],

            "late_probability":
                output["probabilities"]

        })

        prediction_data.to_csv(
            PREDICTION_DIR / filename,
            index=False
        )

        log(
            f"Saved: {filename}"
        )


# ==========================================================
# 11. SAVE COMPARISON REPORT
# ==========================================================

def save_comparison(all_results):

    log("\n" + "=" * 60)

    log("MODEL PERFORMANCE COMPARISON")

    log("=" * 60)

    results_df = pd.DataFrame(
        all_results
    )

    results_df = results_df.sort_values(
        by="PR AUC",
        ascending=False
    )

    comparison_path = (
        REPORT_DIR
        / "ml_model_comparison.csv"
    )

    results_df.to_csv(
        comparison_path,
        index=False
    )

    log(
        results_df.to_string(
            index=False
        )
    )

    best_model = results_df.iloc[0]

    log("\nBEST BASELINE MODEL")

    log(
        f"Model: {best_model['Model']}"
    )

    log(
        f"PR AUC: {best_model['PR AUC']:.4f}"
    )

    with open(
        REPORT_DIR / "ml_model_comparison.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            all_results,
            file,
            indent=4
        )

    return results_df


# ==========================================================
# 12. SAVE FINAL REPORT
# ==========================================================

def save_report():

    report_path = (
        REPORT_DIR
        / "ml_training_report.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "\n".join(report)
        )

    print("\nTraining report saved:")

    print(report_path)


# ==========================================================
# 13. MAIN FUNCTION
# ==========================================================

def main():

    print("\n" + "=" * 65)

    print("PROCRASTINATIONSENSE")

    print("PHASE 6: TRADITIONAL ML MODEL TRAINING")

    print("=" * 65)

    # Step 1: Load data.

    X, y, metadata = load_data()

    # Step 2: Prepare features.

    X_ml, y = prepare_features(
        X,
        y
    )

    del X

    # Step 3: Split by student.

    (
        X_train,
        X_test,
        y_train,
        y_test,
        train_indices,
        test_indices
    ) = split_data(
        X_ml,
        y,
        metadata
    )

    del X_ml

    # Step 4: Initialize models.

    models = create_models()

    # Step 5: Train and evaluate.

    all_results, saved_predictions = train_models(
        models,
        X_train,
        X_test,
        y_train,
        y_test
    )

    # Step 6: Save predictions.

    save_predictions(
        saved_predictions,
        y_test,
        test_indices,
        metadata
    )

    # Step 7: Compare models.

    save_comparison(
        all_results
    )

    # Step 8: Save report.

    save_report()

    print("\n" + "=" * 65)

    print("TRADITIONAL ML TRAINING COMPLETED!")

    print("=" * 65)

    print("\nGenerated files:")

    print("1. models/traditional_ml/")

    print("2. outputs/predictions/")

    print("3. outputs/reports/ml_model_comparison.csv")

    print("4. outputs/reports/ml_training_report.txt")


if __name__ == "__main__":

    main()
