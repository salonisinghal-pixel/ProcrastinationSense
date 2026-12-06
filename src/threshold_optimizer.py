
"""
============================================================
PROJECT: PROCRASTINATIONSENSE
PHASE 11: VALIDATION-BASED THRESHOLD OPTIMIZATION

Models:
    1. GRU
    2. Transformer

Hardware: CPU
Python: 3.12

Target:
    0 = TIMELY
    1 = LATE

Thresholds are selected using validation data only.
Existing test probabilities are used for post-hoc evaluation.
No model retraining is performed.
============================================================
"""

import json
import warnings

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import joblib

from torch.utils.data import TensorDataset, DataLoader

from sklearn.model_selection import GroupShuffleSplit

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    confusion_matrix,
    classification_report
)

from src.train_gru import GRUClassifier
from src.train_transformer import TransformerClassifier


warnings.filterwarnings("ignore")


# ==========================================================
# 1. PROJECT PATHS
# ==========================================================

ROOT = Path(__file__).resolve().parent.parent

SEQUENCE_FILE = (
    ROOT / "outputs/sequences/student_sequences.npz"
)

METADATA_FILE = (
    ROOT / "outputs/sequences/sequence_metadata.csv"
)

SPLIT_FILE = (
    ROOT / "outputs/predictions/ml_split_indices.npz"
)

MODEL_DIR = ROOT / "models/deep_learning"

PREDICTION_DIR = ROOT / "outputs/predictions"

OUTPUT_DIR = ROOT / "outputs/optimization"

REPORT_DIR = OUTPUT_DIR / "reports"

for folder in [OUTPUT_DIR, REPORT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


# ==========================================================
# 2. CONFIGURATION
# ==========================================================

RANDOM_STATE = 42

VALIDATION_SIZE = 0.15

SEQUENCE_LENGTH = 30

BATCH_SIZE = 512

MINIMUM_LATE_RECALL = 0.65

DEVICE = torch.device("cpu")


MODELS = {
    "GRU": {
        "class": GRUClassifier,
        "checkpoint": MODEL_DIR / "gru_best.pt",
        "scaler": MODEL_DIR / "gru_scaler.joblib",
        "test_predictions": PREDICTION_DIR / "gru_predictions.csv"
    },

    "Transformer": {
        "class": TransformerClassifier,
        "checkpoint": MODEL_DIR / "transformer_best.pt",
        "scaler": MODEL_DIR / "transformer_scaler.joblib",
        "test_predictions": PREDICTION_DIR / "transformer_predictions.csv"
    }
}


# ==========================================================
# 3. HELPER FUNCTIONS
# ==========================================================

def section(title):

    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


def validate_files():

    section("VALIDATING REQUIRED FILES")

    required_files = [
        SEQUENCE_FILE,
        METADATA_FILE,
        SPLIT_FILE
    ]

    for model_name, paths in MODELS.items():

        required_files.extend([
            paths["checkpoint"],
            paths["scaler"],
            paths["test_predictions"]
        ])

    for file in required_files:

        if not file.exists():

            raise FileNotFoundError(
                f"Required file missing: {file}"
            )

        print("[FOUND]", file.name)

    print("\nAll required files found.")


# ==========================================================
# 4. LOAD DATA
# ==========================================================

def load_data():

    section("LOADING SEQUENCE DATA")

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

    split = np.load(
        SPLIT_FILE,
        allow_pickle=False
    )

    train_indices = split["train_indices"]

    test_indices = split["test_indices"]

    if X.shape != (len(y), SEQUENCE_LENGTH, 1):

        raise ValueError(
            f"Unexpected sequence shape: {X.shape}"
        )

    if len(metadata) != len(X):

        raise ValueError(
            "Metadata and sequence lengths do not match."
        )

    if not np.isfinite(X).all():

        raise ValueError(
            "Invalid sequence values detected."
        )

    if not np.isin(y, [0, 1]).all():

        raise ValueError(
            "Invalid target labels."
        )

    if not np.array_equal(
        metadata["sample_index"].to_numpy(),
        np.arange(len(X))
    ):

        raise ValueError(
            "Metadata ordering mismatch."
        )

    if not np.array_equal(
        metadata["binary_procrastination_target"]
        .to_numpy(dtype=np.int8),
        y
    ):

        raise ValueError(
            "Metadata target mismatch."
        )

    print("Sequence shape:", X.shape)

    print("Target shape:", y.shape)

    print("Metadata records:", len(metadata))

    print("Original training records:", len(train_indices))

    print("Original testing records:", len(test_indices))

    return (
        X,
        y,
        metadata,
        train_indices,
        test_indices
    )


# ==========================================================
# 5. RECREATE VALIDATION SPLIT
# ==========================================================

def create_validation_split(
    y,
    metadata,
    train_indices,
    test_indices
):

    section("CREATING VALIDATION SPLIT")

    groups = metadata["id_student"].to_numpy()

    train_students = set(groups[train_indices])

    test_students = set(groups[test_indices])

    if train_students & test_students:

        raise ValueError(
            "Student leakage in original split."
        )

    splitter = GroupShuffleSplit(

        n_splits=1,

        test_size=VALIDATION_SIZE,

        random_state=RANDOM_STATE

    )

    fit_positions, validation_positions = next(

        splitter.split(

            train_indices,

            y[train_indices],

            groups=groups[train_indices]

        )

    )

    fit_indices = train_indices[fit_positions]

    validation_indices = train_indices[
        validation_positions
    ]

    fit_students = set(groups[fit_indices])

    validation_students = set(
        groups[validation_indices]
    )

    if fit_students & validation_students:

        raise ValueError(
            "Training-validation student leakage."
        )

    if validation_students & test_students:

        raise ValueError(
            "Validation-test student leakage."
        )

    print("Training records:", len(fit_indices))

    print("Validation records:", len(validation_indices))

    print("Testing records:", len(test_indices))

    print("Student leakage validation: PASSED")

    return fit_indices, validation_indices


# ==========================================================
# 6. SCALE VALIDATION DATA
# ==========================================================

def scale_validation_data(
    X,
    validation_indices,
    scaler_path
):

    scaler = joblib.load(scaler_path)

    transformed = scaler.transform(

        X[validation_indices].reshape(-1, 1)

    )

    transformed = transformed.reshape(

        len(validation_indices),

        SEQUENCE_LENGTH,

        1

    ).astype(np.float32)

    return transformed


# ==========================================================
# 7. LOAD TRAINED MODEL
# ==========================================================

def load_model(model_name, model_config):

    section(f"LOADING {model_name.upper()} MODEL")

    checkpoint = torch.load(

        model_config["checkpoint"],

        map_location=DEVICE,

        weights_only=False

    )

    model = model_config["class"]().to(DEVICE)

    if "model_state_dict" not in checkpoint:

        raise ValueError(
            f"{model_name}: Invalid checkpoint format."
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("Model loaded successfully.")

    if "best_epoch" in checkpoint:

        print("Best training epoch:", checkpoint["best_epoch"])

    if "validation_pr_auc" in checkpoint:

        print(
            "Training validation PR-AUC:",
            round(checkpoint["validation_pr_auc"], 4)
        )

    return model


# ==========================================================
# 8. GENERATE VALIDATION PROBABILITIES
# ==========================================================

def predict_probabilities(model, X):

    dataset = TensorDataset(
        torch.from_numpy(X)
    )

    loader = DataLoader(

        dataset,

        batch_size=BATCH_SIZE,

        shuffle=False

    )

    probabilities = []

    model.eval()

    with torch.no_grad():

        for (batch_X,) in loader:

            batch_X = batch_X.to(DEVICE)

            logits = model(batch_X)

            probs = torch.sigmoid(logits)

            probabilities.extend(
                probs.cpu().numpy()
            )

    probabilities = np.asarray(
        probabilities
    ).reshape(-1)

    if not np.isfinite(probabilities).all():

        raise ValueError(
            "Invalid model probabilities."
        )

    if not np.all(
        (probabilities >= 0) &
        (probabilities <= 1)
    ):

        raise ValueError(
            "Probabilities outside 0-1 range."
        )

    return probabilities


# ==========================================================
# 9. THRESHOLD OPTIMIZATION
# ==========================================================

def optimize_threshold(y_true, probabilities):

    section("OPTIMIZING CLASSIFICATION THRESHOLD")

    precision, recall, thresholds = (
        precision_recall_curve(
            y_true,
            probabilities
        )
    )

    # precision and recall have one extra final
    # element compared with thresholds.

    precision = precision[:-1]

    recall = recall[:-1]

    f1_values = (

        2 * precision * recall /

        (precision + recall + 1e-10)

    )

    # Preserve a minimum recall of 65%.

    valid = recall >= MINIMUM_LATE_RECALL

    if not np.any(valid):

        raise ValueError(
            "No threshold satisfies the minimum recall requirement."
        )

    valid_indices = np.where(valid)[0]

    # Highest F1, then highest precision.

    best_index = max(

        valid_indices,

        key=lambda i: (
            f1_values[i],
            precision[i],
            thresholds[i]
        )

    )

    best_threshold = float(
        thresholds[best_index]
    )

    predictions = (
        probabilities >= best_threshold
    ).astype(np.int8)

    print(
        f"Minimum required recall: {MINIMUM_LATE_RECALL:.2f}"
    )

    print(
        f"Selected threshold: {best_threshold:.4f}"
    )

    print(
        f"Validation precision: {precision_score(y_true, predictions, zero_division=0):.4f}"
    )

    print(
        f"Validation recall: {recall_score(y_true, predictions, zero_division=0):.4f}"
    )

    print(
        f"Validation F1: {f1_score(y_true, predictions, zero_division=0):.4f}"
    )

    return best_threshold


# ==========================================================
# 10. CALCULATE PERFORMANCE METRICS
# ==========================================================

def calculate_metrics(
    model_name,
    y_true,
    probabilities,
    threshold
):

    predictions = (
        probabilities >= threshold
    ).astype(np.int8)

    metrics = {

        "Model": model_name,

        "Threshold": float(threshold),

        "Accuracy": float(
            accuracy_score(y_true, predictions)
        ),

        "Balanced Accuracy": float(
            balanced_accuracy_score(y_true, predictions)
        ),

        "Precision Late": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "Recall Late": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "F1 Late": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "ROC AUC": float(
            roc_auc_score(y_true, probabilities)
        ),

        "PR AUC": float(
            average_precision_score(
                y_true,
                probabilities
            )
        )

    }

    return metrics, predictions


# ==========================================================
# 11. LOAD AND ALIGN EXISTING TEST PREDICTIONS
# ==========================================================

def load_test_predictions(
    model_name,
    model_config,
    metadata,
    test_indices,
    y
):

    df = pd.read_csv(
        model_config["test_predictions"]
    )

    required = [
        "id_student",
        "id_assessment",
        "actual_target",
        "late_probability"
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:

        raise ValueError(
            f"{model_name}: Missing columns {missing}"
        )

    keys = ["id_student", "id_assessment"]

    if df.duplicated(keys).any():

        raise ValueError(
            f"{model_name}: Duplicate test records."
        )

    expected = metadata.iloc[
        test_indices
    ][keys].copy()

    expected["expected_target"] = y[test_indices]

    aligned = expected.merge(

        df[keys + [
            "actual_target",
            "late_probability"
        ]],

        on=keys,

        how="left",

        validate="one_to_one",

        indicator=True

    )

    if not (aligned["_merge"] == "both").all():

        raise ValueError(
            f"{model_name}: Test prediction records do not match."
        )

    if aligned["actual_target"].isna().any():

        raise ValueError(
            f"{model_name}: Missing actual targets."
        )

    actual = pd.to_numeric(
        aligned["actual_target"],
        errors="raise"
    ).to_numpy(dtype=np.int8)

    if not np.array_equal(
        actual,
        aligned["expected_target"].to_numpy(dtype=np.int8)
    ):

        raise ValueError(
            f"{model_name}: Test targets do not match."
        )

    probabilities = pd.to_numeric(
        aligned["late_probability"],
        errors="coerce"
    ).to_numpy()

    if not np.isfinite(probabilities).all():

        raise ValueError(
            f"{model_name}: Invalid test probabilities."
        )

    if not np.all(
        (probabilities >= 0) &
        (probabilities <= 1)
    ):

        raise ValueError(
            f"{model_name}: Invalid probability range."
        )

    print(
        f"{model_name}: {len(aligned):,} test records aligned."
    )

    return aligned, probabilities


# ==========================================================
# 12. SAVE VALIDATION PREDICTIONS
# ==========================================================

def save_validation_predictions(
    model_name,
    metadata,
    validation_indices,
    y_validation,
    probabilities,
    threshold
):

    predictions = (
        probabilities >= threshold
    ).astype(np.int8)

    validation_metadata = metadata.iloc[
        validation_indices
    ].reset_index(drop=True)

    output = pd.DataFrame({

        "id_student":
            validation_metadata["id_student"],

        "id_assessment":
            validation_metadata["id_assessment"],

        "actual_target":
            y_validation,

        "predicted_target":
            predictions,

        "late_probability":
            probabilities

    })

    output.to_csv(

        OUTPUT_DIR /
        f"{model_name.lower()}_validation_predictions.csv",

        index=False

    )


# ==========================================================
# 13. MAIN EXECUTION
# ==========================================================

def main():

    section("PROCRASTINATIONSENSE")

    print("PHASE 11: THRESHOLD OPTIMIZATION")

    print("Device: CPU")

    print("Minimum late recall:", MINIMUM_LATE_RECALL)

    validate_files()

    # Load dataset.

    (
        X,
        y,
        metadata,
        train_indices,
        test_indices
    ) = load_data()

    # Recreate the exact training validation split.

    fit_indices, validation_indices = (
        create_validation_split(
            y,
            metadata,
            train_indices,
            test_indices
        )
    )

    y_validation = y[
        validation_indices
    ]

    y_test = y[
        test_indices
    ]

    results = {}

    thresholds = {}

    validation_predictions = {}

    test_predictions = {}

    # Process GRU and Transformer.

    for model_name, model_config in MODELS.items():

        section(f"PROCESSING {model_name.upper()}")

        # Load trained model.

        model = load_model(
            model_name,
            model_config
        )

        # Scale validation data using saved scaler.

        X_validation = scale_validation_data(

            X,

            validation_indices,

            model_config["scaler"]

        )

        # Predict validation probabilities.

        validation_probabilities = predict_probabilities(

            model,

            X_validation

        )

        # Optimize threshold on validation only.

        threshold = optimize_threshold(

            y_validation,

            validation_probabilities

        )

        thresholds[model_name] = threshold

        validation_metrics, val_predictions = (
            calculate_metrics(
                model_name,
                y_validation,
                validation_probabilities,
                threshold
            )
        )

        validation_predictions[model_name] = (
            validation_probabilities
        )

        save_validation_predictions(

            model_name,

            metadata,

            validation_indices,

            y_validation,

            validation_probabilities,

            threshold

        )

        # Load existing test probabilities.
        # Do not optimize threshold on test data.

        test_df, test_probabilities = (
            load_test_predictions(
                model_name,
                model_config,
                metadata,
                test_indices,
                y
            )
        )

        test_metrics, test_pred = calculate_metrics(

            model_name,

            y_test,

            test_probabilities,

            threshold

        )

        results[model_name] = {

            "validation": validation_metrics,

            "test": test_metrics

        }

        test_predictions[model_name] = {

            "data": test_df,

            "probabilities": test_probabilities,

            "predictions": test_pred

        }

        # Free model memory.

        del model

        del X_validation

        print("\nValidation and test evaluation completed.")

    # ======================================================
    # 14. VALIDATION MODEL COMPARISON
    # ======================================================

    section("VALIDATION MODEL COMPARISON")

    validation_comparison = pd.DataFrame([

        results[name]["validation"]

        for name in MODELS

    ])

    validation_comparison = (
        validation_comparison.sort_values(
            "F1 Late",
            ascending=False
        )
    )

    print(
        validation_comparison.to_string(index=False)
    )

    validation_comparison.to_csv(

        OUTPUT_DIR /
        "validation_model_comparison.csv",

        index=False

    )

    # Select model using validation results only.

    best_model = validation_comparison.iloc[0]["Model"]

    selected_threshold = thresholds[best_model]

    # ======================================================
    # 15. POST-HOC TEST COMPARISON
    # ======================================================

    section("POST-HOC TEST PERFORMANCE")

    test_comparison = pd.DataFrame([

        results[name]["test"]

        for name in MODELS

    ])

    print(
        test_comparison.to_string(index=False)
    )

    test_comparison.to_csv(

        OUTPUT_DIR /
        "optimized_test_model_comparison.csv",

        index=False

    )

    # ======================================================
    # 16. SAVE FINAL MODEL SELECTION
    # ======================================================

    section("FINAL MODEL SELECTION")

    selection = {

        "selected_model": best_model,

        "selected_threshold": float(
            selected_threshold
        ),

        "selection_metric": "Validation F1 Late",

        "minimum_validation_late_recall":
            MINIMUM_LATE_RECALL,

        "thresholds": thresholds,

        "validation_results": {

            name: results[name]["validation"]

            for name in MODELS

        },

        "post_hoc_test_results": {

            name: results[name]["test"]

            for name in MODELS

        },

        "methodology": (
            "Thresholds optimized using validation data only. "
            "Test results are post-hoc because the test set "
            "was evaluated in earlier project phases."
        )

    }

    with open(

        OUTPUT_DIR / "final_model_selection.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(
            selection,
            file,
            indent=4
        )

    # Save selected model's test predictions.

    selected_test = test_predictions[best_model]

    selected_df = selected_test["data"].copy()

    selected_df["predicted_target"] = (
        selected_test["predictions"]
    )

    selected_df["late_probability"] = (
        selected_test["probabilities"]
    )

    selected_df.to_csv(

        OUTPUT_DIR / "final_optimized_predictions.csv",

        index=False

    )

    # ======================================================
    # 17. FINAL REPORT
    # ======================================================

    report_path = REPORT_DIR / "threshold_optimization_report.txt"

    with open(

        report_path,

        "w",

        encoding="utf-8"

    ) as file:

        file.write("PROCRASTINATIONSENSE\n")

        file.write("PHASE 11: THRESHOLD OPTIMIZATION\n")

        file.write("=" * 65 + "\n\n")

        file.write(
            f"Minimum required late recall: "
            f"{MINIMUM_LATE_RECALL}\n\n"
        )

        file.write("OPTIMIZED THRESHOLDS\n")

        for name, threshold in thresholds.items():

            file.write(
                f"{name}: {threshold:.6f}\n"
            )

        file.write("\nVALIDATION COMPARISON\n")

        file.write(
            validation_comparison.to_string(index=False)
        )

        file.write("\n\nPOST-HOC TEST COMPARISON\n")

        file.write(
            test_comparison.to_string(index=False)
        )

        file.write("\n\nSELECTED MODEL\n")

        file.write(f"Model: {best_model}\n")

        file.write(
            f"Threshold: {selected_threshold:.6f}\n"
        )

        file.write("\nIMPORTANT METHODOLOGY NOTE\n")

        file.write(
            "Threshold optimization used validation data only. "
            "Test metrics are post-hoc results because the test "
            "set was previously evaluated during earlier phases. "
            "A new untouched student-level holdout would be "
            "required for an independent final performance estimate.\n"
        )

    # ======================================================
    # 18. COMPLETION
    # ======================================================

    section("PHASE 11 COMPLETED SUCCESSFULLY!")

    print("Selected model:", best_model)

    print(
        "Selected threshold:",
        round(selected_threshold, 4)
    )

    print("\nGenerated files:")

    print("1. outputs/optimization/validation_model_comparison.csv")

    print("2. outputs/optimization/optimized_test_model_comparison.csv")

    print("3. outputs/optimization/final_model_selection.json")

    print("4. outputs/optimization/final_optimized_predictions.csv")

    print("5. outputs/optimization/gru_validation_predictions.csv")

    print("6. outputs/optimization/transformer_validation_predictions.csv")

    print("7. outputs/optimization/reports/threshold_optimization_report.txt")

    print("\nNEXT PHASE: FINAL MODEL VALIDATION")

    print("=" * 65)


if __name__ == "__main__":

    main()
