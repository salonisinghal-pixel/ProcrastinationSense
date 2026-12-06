
"""
ProcrastinationSense
Phase 12: Final Model Validation

Selected model: GRU
Threshold: Loaded from final_model_selection.json

Uses existing optimized predictions.
Does NOT retrain any model.
"""

import json
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    roc_curve,
    precision_recall_curve
)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

OPTIMIZATION_DIR = PROJECT_ROOT / "outputs" / "optimization"

SELECTION_FILE = (
    OPTIMIZATION_DIR / "final_model_selection.json"
)

PREDICTION_FILE = (
    OPTIMIZATION_DIR / "final_optimized_predictions.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "outputs" / "final_validation"
)

GRAPH_DIR = OUTPUT_DIR / "graphs"
REPORT_DIR = OUTPUT_DIR / "reports"

PREDICTION_OUTPUT = (
    OUTPUT_DIR / "final_validation_predictions.csv"
)

METRICS_FILE = (
    REPORT_DIR / "final_validation_metrics.json"
)

REPORT_FILE = (
    REPORT_DIR / "final_validation_report.txt"
)

CLASSIFICATION_FILE = (
    REPORT_DIR / "classification_report.csv"
)

COMPARISON_FILE = (
    REPORT_DIR / "selected_model_summary.csv"
)


# ============================================================
# 2. DIRECTORY INITIALIZATION
# ============================================================

def initialize_directories():

    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("PROCRASTINATIONSENSE - PHASE 12")
    print("FINAL MODEL VALIDATION")
    print("=" * 65)

    print("\nOutput directories initialized.")


# ============================================================
# 3. LOAD MODEL SELECTION CONFIGURATION
# ============================================================

def load_model_selection():

    print("\n" + "=" * 65)
    print("LOADING FINAL MODEL SELECTION")
    print("=" * 65)

    if not SELECTION_FILE.exists():
        raise FileNotFoundError(
            f"Model selection file not found: {SELECTION_FILE}"
        )

    with open(SELECTION_FILE, "r", encoding="utf-8") as file:
        selection = json.load(file)

    required_keys = [
        "selected_model",
        "selected_threshold",
        "selection_metric",
        "validation_results",
        "post_hoc_test_results"
    ]

    for key in required_keys:
        if key not in selection:
            raise ValueError(
                f"Missing selection configuration: {key}"
            )

    model_name = selection["selected_model"]
    threshold = float(selection["selected_threshold"])

    if model_name not in ["GRU", "Transformer"]:
        raise ValueError(
            f"Unsupported selected model: {model_name}"
        )

    if not 0 < threshold < 1:
        raise ValueError("Invalid classification threshold.")

    print(f"Selected model: {model_name}")
    print(f"Selection metric: {selection['selection_metric']}")
    print(f"Selected threshold: {threshold:.10f}")

    print("\nValidation results:")

    selected_metrics = selection[
        "validation_results"
    ][model_name]

    for key, value in selected_metrics.items():
        if key != "Model":
            print(f"{key}: {value}")

    print("\nModel selection loaded successfully.")

    return selection, model_name, threshold


# ============================================================
# 4. LOAD OPTIMIZED PREDICTIONS
# ============================================================

def load_predictions():

    print("\n" + "=" * 65)
    print("LOADING OPTIMIZED PREDICTIONS")
    print("=" * 65)

    if not PREDICTION_FILE.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {PREDICTION_FILE}"
        )

    data = pd.read_csv(PREDICTION_FILE)

    print(f"Prediction records: {len(data):,}")
    print(f"Available columns: {list(data.columns)}")

    required_columns = [
        "id_student",
        "id_assessment",
        "actual_target",
        "late_probability"
    ]

    for column in required_columns:
        if column not in data.columns:
            raise ValueError(
                f"Required column missing: {column}"
            )

    return data


# ============================================================
# 5. VALIDATE INPUT DATA
# ============================================================

def validate_predictions(data):

    print("\n" + "=" * 65)
    print("VALIDATING PREDICTION DATA")
    print("=" * 65)

    missing = data[
        [
            "id_student",
            "id_assessment",
            "actual_target",
            "late_probability"
        ]
    ].isnull().sum()

    print("\nMissing values:")
    print(missing.to_string())

    if missing.sum() > 0:
        raise ValueError(
            "Missing values detected in required prediction columns."
        )

    y_true = data["actual_target"].astype(int).to_numpy()

    probabilities = pd.to_numeric(
        data["late_probability"],
        errors="coerce"
    ).to_numpy(dtype=float)

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError(
            "Actual target must contain only 0 and 1."
        )

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Invalid or non-finite prediction probabilities."
        )

    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError(
            "Probabilities must be between 0 and 1."
        )

    if len(np.unique(y_true)) < 2:
        raise ValueError(
            "Both target classes are required for evaluation."
        )

    if "expected_target" in data.columns:

        mismatch = (
            data["expected_target"].astype(int)
            != data["actual_target"].astype(int)
        ).sum()

        print(f"\nExpected/actual target mismatches: {mismatch}")

    if "_merge" in data.columns:

        print("\nMerge status:")
        print(data["_merge"].value_counts().to_string())

    duplicate_count = data.duplicated(
        subset=["id_student", "id_assessment"]
    ).sum()

    print(f"\nDuplicate student-assessment pairs: {duplicate_count}")

    if duplicate_count > 0:
        raise ValueError(
            "Duplicate student-assessment prediction records detected."
        )

    print("\nPrediction data validation: PASSED")

    return y_true, probabilities


# ============================================================
# 6. GENERATE FINAL PREDICTIONS
# ============================================================

def generate_predictions(
    data,
    y_true,
    probabilities,
    threshold
):

    print("\n" + "=" * 65)
    print("GENERATING FINAL CLASSIFICATIONS")
    print("=" * 65)

    predicted = (
        probabilities >= threshold
    ).astype(int)

    output = data.copy()

    output["final_threshold"] = threshold

    output["final_predicted_target"] = predicted

    output["prediction_status"] = np.where(
        predicted == y_true,
        "Correct",
        "Incorrect"
    )

    output["predicted_class"] = np.where(
        predicted == 1,
        "LATE",
        "TIMELY"
    )

    output.to_csv(
        PREDICTION_OUTPUT,
        index=False
    )

    print(f"Threshold: {threshold:.6f}")

    print("\nActual distribution:")
    print(pd.Series(y_true).value_counts().sort_index())

    print("\nPredicted distribution:")
    print(pd.Series(predicted).value_counts().sort_index())

    print(f"\nSaved predictions: {PREDICTION_OUTPUT}")

    return predicted, output


# ============================================================
# 7. CALCULATE EVALUATION METRICS
# ============================================================

def calculate_metrics(
    y_true,
    probabilities,
    predicted,
    model_name,
    threshold
):

    print("\n" + "=" * 65)
    print("CALCULATING FINAL EVALUATION METRICS")
    print("=" * 65)

    metrics = {

        "Model": model_name,

        "Threshold": float(threshold),

        "Total Samples": int(len(y_true)),

        "Accuracy": float(
            accuracy_score(y_true, predicted)
        ),

        "Balanced Accuracy": float(
            balanced_accuracy_score(y_true, predicted)
        ),

        "Precision Late": float(
            precision_score(
                y_true,
                predicted,
                pos_label=1,
                zero_division=0
            )
        ),

        "Recall Late": float(
            recall_score(
                y_true,
                predicted,
                pos_label=1,
                zero_division=0
            )
        ),

        "F1 Late": float(
            f1_score(
                y_true,
                predicted,
                pos_label=1,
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

    print("\nFINAL METRICS")

    for name, value in metrics.items():

        if isinstance(value, float):
            print(f"{name}: {value:.6f}")

        else:
            print(f"{name}: {value}")

    return metrics


# ============================================================
# 8. CLASSIFICATION REPORT
# ============================================================

def generate_classification_report(y_true, predicted):

    print("\n" + "=" * 65)
    print("CLASSIFICATION REPORT")
    print("=" * 65)

    report = classification_report(
        y_true,
        predicted,
        labels=[0, 1],
        target_names=["TIMELY", "LATE"],
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    print(report_df.to_string())

    report_df.to_csv(CLASSIFICATION_FILE)

    print(
        f"\nClassification report saved: {CLASSIFICATION_FILE}"
    )

    return report_df


# ============================================================
# 9. CONFUSION MATRIX
# ============================================================

def plot_confusion_matrix(y_true, predicted):

    print("\nGenerating confusion matrix...")

    cm = confusion_matrix(
        y_true,
        predicted,
        labels=[0, 1]
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["TIMELY", "LATE"]
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        colorbar=False
    )

    ax.set_title(
        "GRU Final Prediction Confusion Matrix"
    )

    plt.tight_layout()

    path = GRAPH_DIR / "final_confusion_matrix.png"

    plt.savefig(path, dpi=300, bbox_inches="tight")

    plt.close(fig)

    print(f"Saved: {path}")

    return cm


# ============================================================
# 10. ROC CURVE
# ============================================================

def plot_roc_curve(y_true, probabilities):

    print("\nGenerating ROC curve...")

    fpr, tpr, _ = roc_curve(
        y_true,
        probabilities
    )

    auc = roc_auc_score(
        y_true,
        probabilities
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.plot(
        fpr,
        tpr,
        label=f"Selected GRU (AUC = {auc:.4f})"
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random classifier"
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")

    ax.set_title("Final ROC Curve")

    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()

    path = GRAPH_DIR / "final_roc_curve.png"

    plt.savefig(path, dpi=300, bbox_inches="tight")

    plt.close(fig)

    print(f"Saved: {path}")


# ============================================================
# 11. PRECISION-RECALL CURVE
# ============================================================

def plot_precision_recall_curve(
    y_true,
    probabilities
):

    print("\nGenerating Precision-Recall curve...")

    precision, recall, _ = precision_recall_curve(
        y_true,
        probabilities
    )

    ap = average_precision_score(
        y_true,
        probabilities
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.plot(
        recall,
        precision,
        label=f"GRU (PR AUC = {ap:.4f})"
    )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")

    ax.set_title("Final Precision-Recall Curve")

    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()

    path = GRAPH_DIR / "final_precision_recall_curve.png"

    plt.savefig(path, dpi=300, bbox_inches="tight")

    plt.close(fig)

    print(f"Saved: {path}")


# ============================================================
# 12. PROBABILITY DISTRIBUTION
# ============================================================

def plot_probability_distribution(
    y_true,
    probabilities,
    threshold
):

    print("\nGenerating probability distribution...")

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.hist(
        probabilities[y_true == 0],
        bins=40,
        alpha=0.6,
        label="TIMELY"
    )

    ax.hist(
        probabilities[y_true == 1],
        bins=40,
        alpha=0.6,
        label="LATE"
    )

    ax.axvline(
        threshold,
        linestyle="--",
        linewidth=2,
        label=f"Selected threshold = {threshold:.4f}"
    )

    ax.set_xlabel("Predicted Late Probability")
    ax.set_ylabel("Number of Samples")

    ax.set_title(
        "GRU Predicted Probability Distribution"
    )

    ax.legend()
    ax.grid(alpha=0.2)

    plt.tight_layout()

    path = GRAPH_DIR / "final_probability_distribution.png"

    plt.savefig(path, dpi=300, bbox_inches="tight")

    plt.close(fig)

    print(f"Saved: {path}")


# ============================================================
# 13. SAVE FINAL METRICS
# ============================================================

def save_metrics(
    metrics,
    selection,
    model_name
):

    print("\nSaving final metrics...")

    result = {

        "project": "ProcrastinationSense",

        "phase": 12,

        "evaluation_type": "Post-hoc test evaluation",

        "evaluation_date": datetime.now().isoformat(),

        "selected_model": model_name,

        "selected_threshold": selection[
            "selected_threshold"
        ],

        "selection_metric": selection[
            "selection_metric"
        ],

        "validation_metrics": selection[
            "validation_results"
        ][model_name],

        "post_hoc_test_metrics": metrics,

        "methodology": selection["methodology"]

    }

    with open(
        METRICS_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            result,
            file,
            indent=4
        )

    print(f"Metrics saved: {METRICS_FILE}")

    return result


# ============================================================
# 14. SAVE FINAL VALIDATION REPORT
# ============================================================

def save_final_report(
    metrics,
    cm,
    selection,
    model_name
):

    print("\nSaving final validation report...")

    tn, fp, fn, tp = cm.ravel()

    lines = [

        "=" * 65,

        "PROCRASTINATIONSENSE",

        "PHASE 12 - FINAL MODEL VALIDATION REPORT",

        "=" * 65,

        "",

        "1. SELECTED MODEL",

        f"Model: {model_name}",

        f"Selection Metric: {selection['selection_metric']}",

        f"Threshold: {metrics['Threshold']:.10f}",

        "",

        "2. EVALUATION METHODOLOGY",

        selection["methodology"],

        "",

        "3. FINAL POST-HOC TEST METRICS",

    ]

    for key, value in metrics.items():

        if isinstance(value, float):

            lines.append(
                f"{key}: {value:.6f}"
            )

        else:

            lines.append(
                f"{key}: {value}"
            )

    lines.extend([

        "",

        "4. CONFUSION MATRIX",

        f"True Negatives: {tn}",

        f"False Positives: {fp}",

        f"False Negatives: {fn}",

        f"True Positives: {tp}",

        "",

        "5. GENERATED GRAPHS",

        "final_confusion_matrix.png",

        "final_roc_curve.png",

        "final_precision_recall_curve.png",

        "final_probability_distribution.png",

        "",

        "6. VALIDATION STATUS",

        "Input validation: PASSED",

        "Probability validation: PASSED",

        "Target validation: PASSED",

        "Prediction generation: COMPLETED",

        "Evaluation metrics: COMPLETED",

        "Graph generation: COMPLETED",

        "",

        "IMPORTANT:",

        "These are post-hoc test results, not results from",

        "a previously untouched test set.",

        "",

        "=" * 65,

        "PHASE 12 COMPLETED SUCCESSFULLY",

        "=" * 65

    ])

    with open(
        REPORT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("\n".join(lines))

    print(f"Final report saved: {REPORT_FILE}")


# ============================================================
# 15. SAVE SELECTED MODEL SUMMARY
# ============================================================

def save_model_summary(selection):

    summary = pd.DataFrame(
        selection["validation_results"].values()
    )

    summary.to_csv(
        COMPARISON_FILE,
        index=False
    )

    print(
        f"Model summary saved: {COMPARISON_FILE}"
    )


# ============================================================
# 16. MAIN EXECUTION
# ============================================================

def main():

    try:

        initialize_directories()

        selection, model_name, threshold = (
            load_model_selection()
        )

        data = load_predictions()

        y_true, probabilities = validate_predictions(
            data
        )

        predicted, output = generate_predictions(
            data,
            y_true,
            probabilities,
            threshold
        )

        metrics = calculate_metrics(
            y_true,
            probabilities,
            predicted,
            model_name,
            threshold
        )

        generate_classification_report(
            y_true,
            predicted
        )

        cm = plot_confusion_matrix(
            y_true,
            predicted
        )

        plot_roc_curve(
            y_true,
            probabilities
        )

        plot_precision_recall_curve(
            y_true,
            probabilities
        )

        plot_probability_distribution(
            y_true,
            probabilities,
            threshold
        )

        save_metrics(
            metrics,
            selection,
            model_name
        )

        save_final_report(
            metrics,
            cm,
            selection,
            model_name
        )

        save_model_summary(selection)

        print("\n" + "=" * 65)

        print("PHASE 12 COMPLETED SUCCESSFULLY!")

        print("=" * 65)

        print("\nSELECTED MODEL:", model_name)

        print(f"THRESHOLD: {threshold:.6f}")

        print("\nGENERATED FILES:")

        print("1. outputs/final_validation/final_validation_predictions.csv")

        print("2. outputs/final_validation/reports/")

        print("3. outputs/final_validation/graphs/")

        print("\nNEXT PHASE: STREAMLIT DASHBOARD INTEGRATION")

        print("=" * 65)

    except Exception as error:

        print("\n" + "=" * 65)

        print("FINAL VALIDATION FAILED")

        print("=" * 65)

        print(f"Error: {error}")

        raise


if __name__ == "__main__":
    main()
