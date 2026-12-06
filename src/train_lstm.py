
"""
============================================================
PROJECT: PROCRASTINATIONSENSE
PHASE 7: LSTM DEEP LEARNING MODEL

Input:
    outputs/sequences/student_sequences.npz

Metadata:
    outputs/sequences/sequence_metadata.csv

Train/test split:
    Reuses Phase 6 student-based split.

Validation:
    Additional student-based split from training students.

Model:
    PyTorch LSTM

Hardware:
    CPU

Target:
    0 = TIMELY
    1 = LATE
============================================================
"""

import os
import copy
import json
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import joblib

from pathlib import Path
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
    ROOT / "outputs" / "sequences"
    / "student_sequences.npz"
)

METADATA_FILE = (
    ROOT / "outputs" / "sequences"
    / "sequence_metadata.csv"
)

SPLIT_FILE = (
    ROOT / "outputs" / "predictions"
    / "ml_split_indices.npz"
)

MODEL_DIR = (
    ROOT / "models" / "deep_learning"
)

OUTPUT_DIR = (
    ROOT / "outputs" / "predictions"
)

REPORT_DIR = (
    ROOT / "outputs" / "reports"
)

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

MODEL_PATH = (
    MODEL_DIR / "lstm_best.pt"
)

SCALER_PATH = (
    MODEL_DIR / "lstm_scaler.joblib"
)

HISTORY_PATH = (
    REPORT_DIR / "lstm_training_history.csv"
)

PREDICTION_PATH = (
    OUTPUT_DIR / "lstm_predictions.csv"
)

METRICS_PATH = (
    REPORT_DIR / "lstm_metrics.json"
)

REPORT_PATH = (
    REPORT_DIR / "lstm_training_report.txt"
)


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

    print("Random seed:", RANDOM_STATE)

    print("Device:", DEVICE)


# ==========================================================
# 4. LSTM ARCHITECTURE
# ==========================================================

class LSTMClassifier(nn.Module):

    def __init__(

        self,

        input_size=INPUT_SIZE,

        hidden_size=HIDDEN_SIZE,

        num_layers=NUM_LAYERS,

        dropout=DROPOUT

    ):

        super().__init__()

        self.lstm = nn.LSTM(

            input_size=input_size,

            hidden_size=hidden_size,

            num_layers=num_layers,

            batch_first=True

        )

        self.dropout = nn.Dropout(
            dropout
        )

        self.classifier = nn.Linear(

            hidden_size,

            1

        )

    def forward(self, x):

        # x shape:
        # (batch_size, 30, 1)

        _, (hidden_state, _) = self.lstm(x)

        # Final hidden state.

        final_hidden = hidden_state[-1]

        final_hidden = self.dropout(
            final_hidden
        )

        logits = self.classifier(
            final_hidden
        )

        return logits.squeeze(1)


# ==========================================================
# 5. REPORTING
# ==========================================================

report = []


def log(message):

    print(message)

    report.append(str(message))


# ==========================================================
# 6. LOAD DATASETS
# ==========================================================

def load_data():

    log("\n" + "=" * 60)

    log("LOADING SEQUENCE DATA")

    log("=" * 60)

    required_files = [
        SEQUENCE_FILE,
        METADATA_FILE,
        SPLIT_FILE
    ]

    for file in required_files:

        if not file.exists():

            raise FileNotFoundError(
                f"Required file not found: {file}"
            )

        log(f"[FOUND] {file.name}")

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

    train_indices = split[
        "train_indices"
    ]

    test_indices = split[
        "test_indices"
    ]

    log(f"X shape: {X.shape}")

    log(f"y shape: {y.shape}")

    log(
        f"Metadata records: {len(metadata):,}"
    )

    if X.ndim != 3:

        raise ValueError(
            "Expected 3D sequence data."
        )

    if X.shape[1:] != (30, 1):

        raise ValueError(
            f"Unexpected sequence shape: {X.shape}"
        )

    if len(X) != len(y) or len(X) != len(metadata):

        raise ValueError(
            "Dataset lengths do not match."
        )

    if not np.isfinite(X).all():

        raise ValueError(
            "Invalid input values found."
        )

    if not np.isin(y, [0, 1]).all():

        raise ValueError(
            "Invalid classification labels."
        )

    if not np.array_equal(
        metadata["sample_index"].to_numpy(),
        np.arange(len(X))
    ):

        raise ValueError(
            "Metadata ordering mismatch."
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

    # Validate Phase 6 indices.

    if len(np.intersect1d(
        train_indices,
        test_indices
    )) != 0:

        raise ValueError(
            "Train/test index overlap detected."
        )

    if len(train_indices) + len(test_indices) != len(X):

        raise ValueError(
            "Train/test indices do not cover dataset."
        )

    if not np.array_equal(
        np.sort(
            np.concatenate([
                train_indices,
                test_indices
            ])
        ),
        np.arange(len(X))
    ):

        raise ValueError(
            "Invalid split indices."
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
# 7. CREATE VALIDATION SPLIT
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

    # Verify Phase 6 student separation.

    train_students = set(
        groups[train_indices]
    )

    test_students = set(
        groups[test_indices]
    )

    if train_students & test_students:

        raise ValueError(
            "Student leakage in Phase 6 split."
        )

    # Split Phase 6 training students again.

    splitter = GroupShuffleSplit(

        n_splits=1,

        test_size=VALIDATION_SIZE,

        random_state=RANDOM_STATE

    )

    train_positions, validation_positions = next(

        splitter.split(

            train_indices,

            y[train_indices],

            groups=groups[train_indices]

        )

    )

    fit_indices = train_indices[
        train_positions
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
            "Train/validation student overlap."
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

    log(
        f"Training students: {len(fit_students):,}"
    )

    log(
        f"Validation students: {len(validation_students):,}"
    )

    log(
        f"Testing students: {len(test_students):,}"
    )

    log("Student leakage validation: PASSED")

    return (
        fit_indices,
        validation_indices
    )


# ==========================================================
# 8. SCALE SEQUENCE DATA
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

    # Fit scaler using training data only.

    training_values = X[
        fit_indices
    ].reshape(-1, 1)

    scaler.fit(
        training_values
    )

    del training_values

    def transform(indices):

        values = X[
            indices
        ].reshape(-1, 1)

        transformed = scaler.transform(
            values
        )

        return transformed.reshape(
            len(indices),
            SEQUENCE_LENGTH,
            INPUT_SIZE
        ).astype(np.float32)

    X_train = transform(
        fit_indices
    )

    X_validation = transform(
        validation_indices
    )

    X_test = transform(
        test_indices
    )

    joblib.dump(
        scaler,
        SCALER_PATH
    )

    log("Training-only scaling completed.")

    log(f"Training shape: {X_train.shape}")

    log(
        f"Validation shape: {X_validation.shape}"
    )

    log(f"Testing shape: {X_test.shape}")

    log(f"Scaler saved: {SCALER_PATH}")

    return (
        X_train,
        X_validation,
        X_test
    )


# ==========================================================
# 9. CREATE DATA LOADERS
# ==========================================================

def create_loaders(

    X_train,

    X_validation,

    y,

    fit_indices,

    validation_indices

):

    log("\n" + "=" * 60)

    log("CREATING PYTORCH DATA LOADERS")

    log("=" * 60)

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

        num_workers=0,

        pin_memory=False

    )

    validation_loader = DataLoader(

        validation_dataset,

        batch_size=BATCH_SIZE,

        shuffle=False,

        num_workers=0,

        pin_memory=False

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
        y_train,
        y_validation
    )


# ==========================================================
# 10. VALIDATION FUNCTION
# ==========================================================

def validate_model(

    model,

    loader,

    criterion

):

    model.eval()

    total_loss = 0.0

    all_probabilities = []

    all_targets = []

    with torch.no_grad():

        for batch_X, batch_y in loader:

            batch_X = batch_X.to(
                DEVICE
            )

            batch_y = batch_y.to(
                DEVICE
            )

            logits = model(
                batch_X
            )

            loss = criterion(
                logits,
                batch_y
            )

            probabilities = torch.sigmoid(
                logits
            )

            total_loss += (
                loss.item()
                * len(batch_y)
            )

            all_probabilities.extend(
                probabilities.cpu().numpy()
            )

            all_targets.extend(
                batch_y.cpu().numpy()
            )

    average_loss = (
        total_loss / len(loader.dataset)
    )

    all_probabilities = np.asarray(
        all_probabilities
    )

    all_targets = np.asarray(
        all_targets
    )

    pr_auc = average_precision_score(
        all_targets,
        all_probabilities
    )

    return (
        average_loss,
        pr_auc
    )


# ==========================================================
# 11. TRAINING LOOP
# ==========================================================

def train_model(

    model,

    train_loader,

    validation_loader,

    y_train

):

    log("\n" + "=" * 60)

    log("STARTING LSTM TRAINING")

    log("=" * 60)

    positive_count = np.sum(
        y_train == 1
    )

    negative_count = np.sum(
        y_train == 0
    )

    if positive_count == 0:

        raise ValueError(
            "No positive training samples."
        )

    pos_weight = (
        negative_count / positive_count
    )

    log(
        f"Positive training records: {positive_count:,}"
    )

    log(
        f"Negative training records: {negative_count:,}"
    )

    log(
        f"Positive class weight: {pos_weight:.4f}"
    )

    criterion = nn.BCEWithLogitsLoss(

        pos_weight=torch.tensor(
            pos_weight,
            dtype=torch.float32,
            device=DEVICE
        )

    )

    optimizer = torch.optim.AdamW(

        model.parameters(),

        lr=LEARNING_RATE,

        weight_decay=WEIGHT_DECAY

    )

    best_validation_pr_auc = -1.0

    best_state = None

    best_epoch = 0

    patience_counter = 0

    history = []

    for epoch in range(1, MAX_EPOCHS + 1):

        model.train()

        running_loss = 0.0

        for batch_X, batch_y in train_loader:

            batch_X = batch_X.to(
                DEVICE
            )

            batch_y = batch_y.to(
                DEVICE
            )

            optimizer.zero_grad()

            logits = model(
                batch_X
            )

            loss = criterion(
                logits,
                batch_y
            )

            loss.backward()

            # Gradient clipping for training stability.

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            running_loss += (
                loss.item()
                * len(batch_y)
            )

        train_loss = (
            running_loss
            / len(train_loader.dataset)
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

        # Early stopping based on validation PR-AUC.

        if (
            validation_pr_auc
            > best_validation_pr_auc + 0.0001
        ):

            best_validation_pr_auc = (
                validation_pr_auc
            )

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

                "validation_pr_auc": (
                    best_validation_pr_auc
                )

            }, MODEL_PATH)

            log("Best model checkpoint saved.")

        else:

            patience_counter += 1

        if patience_counter >= PATIENCE:

            log(
                "Early stopping triggered."
            )

            break

    if best_state is None:

        raise RuntimeError(
            "No valid LSTM checkpoint was created."
        )

    model.load_state_dict(
        best_state
    )

    history_df = pd.DataFrame(
        history
    )

    history_df.to_csv(
        HISTORY_PATH,
        index=False
    )

    log(
        f"Best epoch: {best_epoch}"
    )

    log(
        f"Best validation PR-AUC: "
        f"{best_validation_pr_auc:.4f}"
    )

    log(
        f"Training history saved: {HISTORY_PATH}"
    )

    return model, best_epoch, best_validation_pr_auc


# ==========================================================
# 12. TEST EVALUATION
# ==========================================================

def evaluate_model(

    model,

    X_test,

    y_test

):

    log("\n" + "=" * 60)

    log("FINAL LSTM TEST EVALUATION")

    log("=" * 60)

    model.eval()

    test_dataset = TensorDataset(
        torch.from_numpy(X_test)
    )

    test_loader = DataLoader(

        test_dataset,

        batch_size=BATCH_SIZE,

        shuffle=False,

        num_workers=0

    )

    probabilities = []

    with torch.no_grad():

        for (batch_X,) in test_loader:

            logits = model(
                batch_X.to(DEVICE)
            )

            batch_probabilities = torch.sigmoid(
                logits
            )

            probabilities.extend(
                batch_probabilities.cpu().numpy()
            )

    probabilities = np.asarray(
        probabilities
    )

    predictions = (
        probabilities >= 0.5
    ).astype(np.int8)

    results = {

        "Model": "LSTM",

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

    for metric, value in results.items():

        if metric != "Model":

            log(
                f"{metric}: {value:.4f}"
            )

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

    return results, predictions, probabilities


# ==========================================================
# 13. SAVE PREDICTIONS AND METRICS
# ==========================================================

def save_results(

    results,

    predictions,

    probabilities,

    y_test,

    metadata,

    test_indices

):

    log("\n" + "=" * 60)

    log("SAVING LSTM RESULTS")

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
            results,
            file,
            indent=4
        )

    log(
        f"Predictions saved: {PREDICTION_PATH}"
    )

    log(
        f"Metrics saved: {METRICS_PATH}"
    )

    # Compare with Phase 6 baselines.

    baseline_file = (
        REPORT_DIR
        / "ml_model_comparison.csv"
    )

    if baseline_file.exists():

        baseline = pd.read_csv(
            baseline_file
        )

        comparison = pd.concat(
            [
                baseline,
                pd.DataFrame([results])
            ],
            ignore_index=True
        )

        comparison = comparison.sort_values(
            "PR AUC",
            ascending=False
        )

        comparison.to_csv(
            REPORT_DIR
            / "all_model_comparison.csv",
            index=False
        )

        log("\nALL MODEL COMPARISON")

        log(
            comparison.to_string(
                index=False
            )
        )

        log(
            "Combined comparison saved."
        )

    return prediction_df


# ==========================================================
# 14. SAVE REPORT
# ==========================================================

def save_report():

    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "\n".join(report)
        )

    print("\nTraining report saved:")

    print(REPORT_PATH)


# ==========================================================
# 15. MAIN FUNCTION
# ==========================================================

def main():

    print("\n" + "=" * 65)

    print("PROCRASTINATIONSENSE")

    print("PHASE 7: LSTM DEEP LEARNING TRAINING")

    print("=" * 65)

    set_seed()

    # Step 1: Load datasets.

    (
        X,
        y,
        metadata,
        train_indices,
        test_indices
    ) = load_data()

    # Step 2: Create validation split.

    fit_indices, validation_indices = (
        create_validation_split(
            y,
            metadata,
            train_indices,
            test_indices
        )
    )

    # Step 3: Scale input features.

    (
        X_train,
        X_validation,
        X_test
    ) = scale_data(
        X,
        fit_indices,
        validation_indices,
        test_indices
    )

    # Step 4: Create data loaders.

    (
        train_loader,
        validation_loader,
        y_train,
        y_validation
    ) = create_loaders(
        X_train,
        X_validation,
        y,
        fit_indices,
        validation_indices
    )

    # Step 5: Initialize LSTM.

    log("\n" + "=" * 60)

    log("INITIALIZING LSTM MODEL")

    log("=" * 60)

    model = LSTMClassifier().to(
        DEVICE
    )

    log(str(model))

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    log(
        f"Trainable parameters: {total_parameters:,}"
    )

    # Step 6: Train model.

    model, best_epoch, best_val_pr_auc = (
        train_model(
            model,
            train_loader,
            validation_loader,
            y_train
        )
    )

    # Step 7: Evaluate on untouched test set.

    y_test = y[
        test_indices
    ]

    results, predictions, probabilities = (
        evaluate_model(
            model,
            X_test,
            y_test
        )
    )

    # Step 8: Save results.

    save_results(
        results,
        predictions,
        probabilities,
        y_test,
        metadata,
        test_indices
    )

    # Step 9: Final report.

    log("\n" + "=" * 60)

    log("LSTM TRAINING SUMMARY")

    log("=" * 60)

    log(f"Best epoch: {best_epoch}")

    log(
        f"Best validation PR-AUC: {best_val_pr_auc:.4f}"
    )

    log(
        f"Final test PR-AUC: {results['PR AUC']:.4f}"
    )

    log(
        f"Model checkpoint: {MODEL_PATH}"
    )

    save_report()

    print("\n" + "=" * 65)

    print("LSTM TRAINING COMPLETED SUCCESSFULLY!")

    print("=" * 65)

    print("\nGenerated files:")

    print("1. models/deep_learning/lstm_best.pt")

    print("2. models/deep_learning/lstm_scaler.joblib")

    print("3. outputs/predictions/lstm_predictions.csv")

    print("4. outputs/reports/lstm_metrics.json")

    print("5. outputs/reports/lstm_training_history.csv")

    print("6. outputs/reports/all_model_comparison.csv")

    print("7. outputs/reports/lstm_training_report.txt")


if __name__ == "__main__":

    main()
