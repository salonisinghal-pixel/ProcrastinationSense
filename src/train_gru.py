
"""
============================================================
PROJECT: PROCRASTINATIONSENSE
PHASE 8: GRU DEEP LEARNING MODEL

Dataset: OULAD
Sequence length: 30 days
Prediction horizon: 7 days
Hardware: CPU

Target:
    0 = TIMELY
    1 = LATE

Uses the same Phase 6 student-based test split.
============================================================
"""

import os
import copy
import json
import random

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib

from torch.utils.data import TensorDataset, DataLoader

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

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
    ROOT / "outputs/sequences/student_sequences.npz"
)

METADATA_FILE = (
    ROOT / "outputs/sequences/sequence_metadata.csv"
)

SPLIT_FILE = (
    ROOT / "outputs/predictions/ml_split_indices.npz"
)

MODEL_DIR = ROOT / "models/deep_learning"

OUTPUT_DIR = ROOT / "outputs/predictions"

REPORT_DIR = ROOT / "outputs/reports"

for directory in [
    MODEL_DIR,
    OUTPUT_DIR,
    REPORT_DIR
]:
    directory.mkdir(
        parents=True,
        exist_ok=True
    )


# ==========================================================
# 2. CONFIGURATION
# ==========================================================

RANDOM_STATE = 42

SEQUENCE_LENGTH = 30

INPUT_SIZE = 1

HIDDEN_SIZE = 32

NUM_LAYERS = 1

DROPOUT = 0.2

BATCH_SIZE = 512

LEARNING_RATE = 0.001

WEIGHT_DECAY = 0.0001

MAX_EPOCHS = 30

PATIENCE = 5

VALIDATION_SIZE = 0.15

DEVICE = torch.device("cpu")

MODEL_PATH = MODEL_DIR / "gru_best.pt"

SCALER_PATH = MODEL_DIR / "gru_scaler.joblib"

PREDICTION_PATH = OUTPUT_DIR / "gru_predictions.csv"

METRICS_PATH = REPORT_DIR / "gru_metrics.json"

HISTORY_PATH = REPORT_DIR / "gru_training_history.csv"

REPORT_PATH = REPORT_DIR / "gru_training_report.txt"

COMPARISON_PATH = REPORT_DIR / "all_model_comparison.csv"

report_lines = []


def log(message):

    print(message)

    report_lines.append(str(message))


# ==========================================================
# 3. REPRODUCIBILITY
# ==========================================================

def set_seed():

    random.seed(RANDOM_STATE)

    np.random.seed(RANDOM_STATE)

    torch.manual_seed(RANDOM_STATE)

    torch.set_num_threads(
        min(4, os.cpu_count() or 1)
    )

    log("Random seed: 42")

    log("Device: CPU")


# ==========================================================
# 4. GRU MODEL ARCHITECTURE
# ==========================================================

class GRUClassifier(nn.Module):

    def __init__(self):

        super().__init__()

        self.gru = nn.GRU(

            input_size=INPUT_SIZE,

            hidden_size=HIDDEN_SIZE,

            num_layers=NUM_LAYERS,

            batch_first=True,

            dropout=0.0

        )

        self.dropout = nn.Dropout(DROPOUT)

        self.classifier = nn.Linear(
            HIDDEN_SIZE,
            1
        )

    def forward(self, x):

        # Input:
        # (batch_size, 30, 1)

        output, hidden = self.gru(x)

        # Final hidden state.

        final_hidden = hidden[-1]

        final_hidden = self.dropout(
            final_hidden
        )

        logits = self.classifier(
            final_hidden
        )

        return logits.squeeze(1)


# ==========================================================
# 5. LOAD AND VALIDATE DATA
# ==========================================================

def load_data():

    log("\n" + "=" * 60)

    log("LOADING SEQUENCE DATA")

    log("=" * 60)

    for file in [
        SEQUENCE_FILE,
        METADATA_FILE,
        SPLIT_FILE
    ]:

        if not file.exists():

            raise FileNotFoundError(
                f"Required file missing: {file}"
            )

        log(f"[FOUND] {file.name}")

    sequence_data = np.load(
        SEQUENCE_FILE,
        allow_pickle=False
    )

    X = sequence_data["X"]

    y = sequence_data["y"]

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

    log(f"X shape: {X.shape}")

    log(f"y shape: {y.shape}")

    log(
        f"Metadata records: {len(metadata):,}"
    )

    if X.shape != (
        len(y),
        SEQUENCE_LENGTH,
        INPUT_SIZE
    ):

        raise ValueError(
            "Unexpected sequence dimensions."
        )

    if len(metadata) != len(X):

        raise ValueError(
            "Metadata and sequence lengths differ."
        )

    if not np.isfinite(X).all():

        raise ValueError(
            "Invalid values found in sequence dataset."
        )

    if not np.isin(y, [0, 1]).all():

        raise ValueError(
            "Unexpected target labels."
        )

    if not np.array_equal(
        metadata["sample_index"].to_numpy(),
        np.arange(len(X))
    ):

        raise ValueError(
            "Metadata sample ordering mismatch."
        )

    if not np.array_equal(
        metadata[
            "binary_procrastination_target"
        ].to_numpy(dtype=np.int8),
        y
    ):

        raise ValueError(
            "Target alignment mismatch."
        )

    combined = np.concatenate([
        train_indices,
        test_indices
    ])

    if len(np.unique(combined)) != len(combined):

        raise ValueError(
            "Overlapping train/test indices."
        )

    if not np.array_equal(
        np.sort(combined),
        np.arange(len(X))
    ):

        raise ValueError(
            "Invalid train/test coverage."
        )

    log("Dataset validation: PASSED")

    return (
        X,
        y,
        metadata,
        train_indices,
        test_indices
    )


# ==========================================================
# 6. CREATE VALIDATION SPLIT
# ==========================================================

def create_validation_split(
    y,
    metadata,
    train_indices,
    test_indices
):

    log("\n" + "=" * 60)

    log("CREATING STUDENT-BASED VALIDATION SPLIT")

    log("=" * 60)

    groups = metadata[
        "id_student"
    ].to_numpy()

    train_students = set(
        groups[train_indices]
    )

    test_students = set(
        groups[test_indices]
    )

    if train_students & test_students:

        raise ValueError(
            "Student leakage detected in original split."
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

    fit_indices = train_indices[
        fit_positions
    ]

    validation_indices = train_indices[
        validation_positions
    ]

    fit_students = set(
        groups[fit_indices]
    )

    validation_students = set(
        groups[validation_indices]
    )

    if fit_students & validation_students:

        raise ValueError(
            "Training/validation student overlap."
        )

    if validation_students & test_students:

        raise ValueError(
            "Validation/test student overlap."
        )

    log(
        f"Training records: {len(fit_indices):,}"
    )

    log(
        f"Validation records: {len(validation_indices):,}"
    )

    log(
        f"Testing records: {len(test_indices):,}"
    )

    log("Student leakage validation: PASSED")

    return fit_indices, validation_indices


# ==========================================================
# 7. SCALE DATA
# ==========================================================

def scale_data(
    X,
    fit_indices,
    validation_indices,
    test_indices
):

    log("\n" + "=" * 60)

    log("SCALING SEQUENCE DATA")

    log("=" * 60)

    scaler = StandardScaler()

    scaler.fit(
        X[fit_indices].reshape(-1, 1)
    )

    def transform(indices):

        transformed = scaler.transform(
            X[indices].reshape(-1, 1)
        )

        return transformed.reshape(
            len(indices),
            SEQUENCE_LENGTH,
            INPUT_SIZE
        ).astype(np.float32)

    X_train = transform(fit_indices)

    X_validation = transform(
        validation_indices
    )

    X_test = transform(test_indices)

    joblib.dump(
        scaler,
        SCALER_PATH
    )

    log("Scaler fitted on training data only.")

    log(f"Training shape: {X_train.shape}")

    log(
        f"Validation shape: {X_validation.shape}"
    )

    log(f"Testing shape: {X_test.shape}")

    log(f"Scaler saved: {SCALER_PATH}")

    return X_train, X_validation, X_test


# ==========================================================
# 8. CREATE DATA LOADERS
# ==========================================================

def create_loaders(
    X_train,
    X_validation,
    y,
    fit_indices,
    validation_indices
):

    y_train = y[
        fit_indices
    ].astype(np.float32)

    y_validation = y[
        validation_indices
    ].astype(np.float32)

    train_dataset = TensorDataset(

        torch.from_numpy(X_train),

        torch.from_numpy(y_train)

    )

    validation_dataset = TensorDataset(

        torch.from_numpy(X_validation),

        torch.from_numpy(y_validation)

    )

    train_loader = DataLoader(

        train_dataset,

        batch_size=BATCH_SIZE,

        shuffle=True,

        num_workers=0

    )

    validation_loader = DataLoader(

        validation_dataset,

        batch_size=BATCH_SIZE,

        shuffle=False,

        num_workers=0

    )

    log(
        f"Training batches: {len(train_loader):,}"
    )

    log(
        f"Validation batches: {len(validation_loader):,}"
    )

    return (
        train_loader,
        validation_loader,
        y_train
    )


# ==========================================================
# 9. VALIDATION
# ==========================================================

def validate_model(
    model,
    loader,
    criterion
):

    model.eval()

    total_loss = 0.0

    probabilities = []

    targets = []

    with torch.no_grad():

        for batch_X, batch_y in loader:

            batch_X = batch_X.to(DEVICE)

            batch_y = batch_y.to(DEVICE)

            logits = model(batch_X)

            loss = criterion(
                logits,
                batch_y
            )

            probs = torch.sigmoid(logits)

            total_loss += (
                loss.item() * len(batch_y)
            )

            probabilities.extend(
                probs.cpu().numpy()
            )

            targets.extend(
                batch_y.cpu().numpy()
            )

    average_loss = (
        total_loss / len(loader.dataset)
    )

    pr_auc = average_precision_score(
        targets,
        probabilities
    )

    return average_loss, pr_auc


# ==========================================================
# 10. TRAIN GRU
# ==========================================================

def train_model(
    model,
    train_loader,
    validation_loader,
    y_train
):

    log("\n" + "=" * 60)

    log("STARTING GRU TRAINING")

    log("=" * 60)

    positive_count = np.sum(y_train == 1)

    negative_count = np.sum(y_train == 0)

    if positive_count == 0:

        raise ValueError(
            "No positive training samples."
        )

    positive_weight = (
        negative_count / positive_count
    )

    log(
        f"Timely samples: {negative_count:,}"
    )

    log(
        f"Late samples: {positive_count:,}"
    )

    log(
        f"Positive class weight: {positive_weight:.4f}"
    )

    criterion = nn.BCEWithLogitsLoss(

        pos_weight=torch.tensor(
            positive_weight,
            dtype=torch.float32,
            device=DEVICE
        )

    )

    optimizer = torch.optim.AdamW(

        model.parameters(),

        lr=LEARNING_RATE,

        weight_decay=WEIGHT_DECAY

    )

    best_pr_auc = -1.0

    best_state = None

    best_epoch = 0

    patience_counter = 0

    history = []

    for epoch in range(
        1,
        MAX_EPOCHS + 1
    ):

        model.train()

        running_loss = 0.0

        for batch_X, batch_y in train_loader:

            batch_X = batch_X.to(DEVICE)

            batch_y = batch_y.to(DEVICE)

            optimizer.zero_grad()

            logits = model(batch_X)

            loss = criterion(
                logits,
                batch_y
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            running_loss += (
                loss.item() * len(batch_y)
            )

        train_loss = (
            running_loss / len(train_loader.dataset)
        )

        validation_loss, validation_pr_auc = (
            validate_model(
                model,
                validation_loader,
                criterion
            )
        )

        history.append({

            "epoch": epoch,

            "training_loss": train_loss,

            "validation_loss": validation_loss,

            "validation_pr_auc": validation_pr_auc

        })

        log(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {validation_loss:.4f} | "
            f"Val PR-AUC: {validation_pr_auc:.4f}"
        )

        if validation_pr_auc > best_pr_auc + 0.0001:

            best_pr_auc = validation_pr_auc

            best_epoch = epoch

            best_state = copy.deepcopy(
                model.state_dict()
            )

            patience_counter = 0

            torch.save({

                "model_state_dict": best_state,

                "input_size": INPUT_SIZE,

                "hidden_size": HIDDEN_SIZE,

                "num_layers": NUM_LAYERS,

                "dropout": DROPOUT,

                "sequence_length": SEQUENCE_LENGTH,

                "best_epoch": best_epoch,

                "validation_pr_auc": best_pr_auc

            }, MODEL_PATH)

            log("Best GRU checkpoint saved.")

        else:

            patience_counter += 1

        if patience_counter >= PATIENCE:

            log("Early stopping triggered.")

            break

    if best_state is None:

        raise RuntimeError(
            "GRU training failed to produce a checkpoint."
        )

    model.load_state_dict(best_state)

    pd.DataFrame(history).to_csv(
        HISTORY_PATH,
        index=False
    )

    log(f"Best epoch: {best_epoch}")

    log(
        f"Best validation PR-AUC: {best_pr_auc:.4f}"
    )

    return model, best_epoch, best_pr_auc


# ==========================================================
# 11. FINAL TEST EVALUATION
# ==========================================================

def evaluate_model(
    model,
    X_test,
    y_test
):

    log("\n" + "=" * 60)

    log("FINAL GRU TEST EVALUATION")

    log("=" * 60)

    model.eval()

    dataset = TensorDataset(
        torch.from_numpy(X_test)
    )

    loader = DataLoader(

        dataset,

        batch_size=BATCH_SIZE,

        shuffle=False

    )

    probabilities = []

    with torch.no_grad():

        for (batch_X,) in loader:

            logits = model(
                batch_X.to(DEVICE)
            )

            probs = torch.sigmoid(logits)

            probabilities.extend(
                probs.cpu().numpy()
            )

    probabilities = np.asarray(
        probabilities
    )

    predictions = (
        probabilities >= 0.5
    ).astype(np.int8)

    metrics = {

        "Model": "GRU",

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
                zero_division=0
            )
        ),

        "Recall Late": float(
            recall_score(
                y_test,
                predictions,
                zero_division=0
            )
        ),

        "F1 Late": float(
            f1_score(
                y_test,
                predictions,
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

    for name, value in metrics.items():

        if name != "Model":

            log(f"{name}: {value:.4f}")

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    log("\nCONFUSION MATRIX")

    log(str(matrix))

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

    return metrics, predictions, probabilities


# ==========================================================
# 12. SAVE RESULTS
# ==========================================================

def save_results(
    metrics,
    predictions,
    probabilities,
    y_test,
    metadata,
    test_indices
):

    log("\n" + "=" * 60)

    log("SAVING GRU RESULTS")

    log("=" * 60)

    test_metadata = metadata.iloc[
        test_indices
    ].reset_index(drop=True)

    prediction_df = pd.DataFrame({

        "id_student":
            test_metadata["id_student"],

        "id_assessment":
            test_metadata["id_assessment"],

        "actual_target":
            y_test,

        "predicted_target":
            predictions,

        "late_probability":
            probabilities

    })

    prediction_df.to_csv(
        PREDICTION_PATH,
        index=False
    )

    with open(
        METRICS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    # Update combined comparison.

    if COMPARISON_PATH.exists():

        comparison = pd.read_csv(
            COMPARISON_PATH
        )

        comparison = comparison[
            comparison["Model"] != "GRU"
        ]

        comparison = pd.concat(
            [
                comparison,
                pd.DataFrame([metrics])
            ],
            ignore_index=True
        )

        comparison = comparison.sort_values(
            "PR AUC",
            ascending=False
        )

        comparison.to_csv(
            COMPARISON_PATH,
            index=False
        )

        log("\nUPDATED MODEL COMPARISON")

        log(
            comparison.to_string(
                index=False
            )
        )

    else:

        log(
            "Warning: Combined comparison file not found."
        )

    log(f"Predictions saved: {PREDICTION_PATH}")

    log(f"Metrics saved: {METRICS_PATH}")


# ==========================================================
# 13. SAVE REPORT
# ==========================================================

def save_report():

    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "\n".join(report_lines)
        )

    log(
        f"Report saved: {REPORT_PATH}"
    )


# ==========================================================
# 14. MAIN
# ==========================================================

def main():

    print("\n" + "=" * 65)

    print("PROCRASTINATIONSENSE")

    print("PHASE 8: GRU DEEP LEARNING TRAINING")

    print("=" * 65)

    set_seed()

    # Load data.

    (
        X,
        y,
        metadata,
        train_indices,
        test_indices
    ) = load_data()

    # Create validation split.

    fit_indices, validation_indices = (
        create_validation_split(
            y,
            metadata,
            train_indices,
            test_indices
        )
    )

    # Scale data.

    X_train, X_validation, X_test = scale_data(
        X,
        fit_indices,
        validation_indices,
        test_indices
    )

    # Create loaders.

    (
        train_loader,
        validation_loader,
        y_train
    ) = create_loaders(
        X_train,
        X_validation,
        y,
        fit_indices,
        validation_indices
    )

    # Initialize model.

    log("\n" + "=" * 60)

    log("INITIALIZING GRU MODEL")

    log("=" * 60)

    model = GRUClassifier().to(DEVICE)

    log(str(model))

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    log(
        f"Trainable parameters: {parameters:,}"
    )

    # Train model.

    model, best_epoch, best_val_pr_auc = train_model(
        model,
        train_loader,
        validation_loader,
        y_train
    )

    # Evaluate on test data.

    y_test = y[test_indices]

    metrics, predictions, probabilities = (
        evaluate_model(
            model,
            X_test,
            y_test
        )
    )

    # Save outputs.

    save_results(
        metrics,
        predictions,
        probabilities,
        y_test,
        metadata,
        test_indices
    )

    log("\n" + "=" * 60)

    log("GRU TRAINING SUMMARY")

    log("=" * 60)

    log(f"Best epoch: {best_epoch}")

    log(
        f"Best validation PR-AUC: {best_val_pr_auc:.4f}"
    )

    log(
        f"Final test PR-AUC: {metrics['PR AUC']:.4f}"
    )

    log(f"Model saved: {MODEL_PATH}")

    save_report()

    print("\n" + "=" * 65)

    print("GRU TRAINING COMPLETED SUCCESSFULLY!")

    print("=" * 65)

    print("\nGenerated files:")

    print("1. models/deep_learning/gru_best.pt")

    print("2. models/deep_learning/gru_scaler.joblib")

    print("3. outputs/predictions/gru_predictions.csv")

    print("4. outputs/reports/gru_metrics.json")

    print("5. outputs/reports/gru_training_history.csv")

    print("6. outputs/reports/all_model_comparison.csv")

    print("7. outputs/reports/gru_training_report.txt")


if __name__ == "__main__":

    main()
