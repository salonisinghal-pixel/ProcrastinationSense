
"""
ProcrastinationSense
PHASE 10: Comparative Model Evaluation

Evaluates:
1. Logistic Regression
2. Random Forest
3. LSTM
4. GRU
5. Transformer

Uses existing prediction CSV files.
No model retraining is performed.
"""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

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
    roc_curve,
    precision_recall_curve
)

warnings.filterwarnings("ignore")

# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parent.parent

PREDICTION_DIR = ROOT / "outputs" / "predictions"

OUTPUT_DIR = ROOT / "outputs" / "evaluation"

GRAPH_DIR = OUTPUT_DIR / "graphs"

REPORT_DIR = OUTPUT_DIR / "reports"

for folder in [OUTPUT_DIR, GRAPH_DIR, REPORT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

MODEL_FILES = {
    "Logistic Regression":
        "logistic_regression_predictions.csv",

    "Random Forest":
        "random_forest_predictions.csv",

    "LSTM":
        "lstm_predictions.csv",

    "GRU":
        "gru_predictions.csv",

    "Transformer":
        "transformer_predictions.csv"
}

KEYS = ["id_student", "id_assessment"]

REQUIRED_COLUMNS = KEYS + [
    "actual_target",
    "predicted_target",
    "late_probability"
]

sns.set_theme(style="whitegrid")


# ==========================================================
# 2. HELPER FUNCTIONS
# ==========================================================

def print_section(title):

    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


def normalize_binary(series, column_name):

    """
    Convert target values into binary labels.

    0 = TIMELY
    1 = LATE
    """

    text = series.astype(str).str.strip().str.lower()

    mapping = {
        "timely": 0,
        "late": 1,
        "false": 0,
        "true": 1,
        "0": 0,
        "1": 1,
        "0.0": 0,
        "1.0": 1
    }

    mapped = text.map(mapping)

    numeric = pd.to_numeric(
        series,
        errors="coerce"
    )

    result = mapped.fillna(numeric)

    if result.isna().any():
        raise ValueError(
            f"Invalid values found in {column_name}"
        )

    result = result.astype(int)

    if not set(result.unique()).issubset({0, 1}):
        raise ValueError(
            f"{column_name} must contain only 0 and 1"
        )

    return result


# ==========================================================
# 3. LOAD AND VALIDATE PREDICTION FILES
# ==========================================================

def load_predictions():

    print_section("PHASE 10: LOADING PREDICTIONS")

    datasets = {}

    for model_name, filename in MODEL_FILES.items():

        file_path = PREDICTION_DIR / filename

        if not file_path.exists():

            raise FileNotFoundError(
                f"Missing prediction file: {file_path}"
            )

        df = pd.read_csv(file_path)

        missing_columns = [
            col for col in REQUIRED_COLUMNS
            if col not in df.columns
        ]

        if missing_columns:

            raise ValueError(
                f"{model_name}: Missing columns "
                f"{missing_columns}"
            )

        if df[KEYS].isnull().any().any():
            raise ValueError(
                f"{model_name}: Missing student/assessment IDs"
            )

        if df.duplicated(KEYS).any():
            raise ValueError(
                f"{model_name}: Duplicate student-assessment pairs"
            )

        df["actual_target"] = normalize_binary(
            df["actual_target"],
            "actual_target"
        )

        df["predicted_target"] = normalize_binary(
            df["predicted_target"],
            "predicted_target"
        )

        df["late_probability"] = pd.to_numeric(
            df["late_probability"],
            errors="coerce"
        )

        if df["late_probability"].isna().any():
            raise ValueError(
                f"{model_name}: Invalid probability values"
            )

        if not df["late_probability"].between(0, 1).all():
            raise ValueError(
                f"{model_name}: Probabilities must be between 0 and 1"
            )

        datasets[model_name] = df

        print(
            f"[FOUND] {model_name}: "
            f"{len(df):,} prediction records"
        )

    print("\nAll five prediction files loaded successfully.")

    return datasets


# ==========================================================
# 4. ALIGN COMMON TEST RECORDS
# ==========================================================

def align_predictions(datasets):

    print_section("ALIGNING MODEL PREDICTIONS")

    common_keys = None

    for model_name, df in datasets.items():

        current_keys = df[KEYS].copy()

        if common_keys is None:

            common_keys = current_keys

        else:

            common_keys = common_keys.merge(
                current_keys,
                on=KEYS,
                how="inner",
                validate="one_to_one"
            )

    if common_keys is None or len(common_keys) == 0:

        raise ValueError(
            "No common student-assessment records found."
        )

    common_keys = common_keys.sort_values(
        KEYS
    ).reset_index(drop=True)

    aligned = {}

    reference_actual = None

    for model_name, df in datasets.items():

        current = df.merge(
            common_keys,
            on=KEYS,
            how="inner",
            validate="one_to_one"
        )

        current = current.sort_values(
            KEYS
        ).reset_index(drop=True)

        actual = current["actual_target"].to_numpy()

        if reference_actual is None:

            reference_actual = actual

        elif not np.array_equal(
            reference_actual,
            actual
        ):

            raise ValueError(
                f"Actual targets do not match for {model_name}."
            )

        aligned[model_name] = current

        print(
            f"{model_name}: {len(current):,} aligned records"
        )

    print(
        f"\nCommon evaluation records: "
        f"{len(common_keys):,}"
    )

    print("Student-assessment alignment: PASSED")

    return aligned


# ==========================================================
# 5. EVALUATE EACH MODEL
# ==========================================================

def evaluate_models(datasets):

    print_section("MODEL PERFORMANCE EVALUATION")

    results = {}

    for model_name, df in datasets.items():

        y_true = df["actual_target"].to_numpy()

        y_pred = df["predicted_target"].to_numpy()

        y_prob = df["late_probability"].to_numpy()

        metrics = {

            "Model": model_name,

            "Accuracy": accuracy_score(
                y_true, y_pred
            ),

            "Balanced Accuracy": balanced_accuracy_score(
                y_true, y_pred
            ),

            "Precision Late": precision_score(
                y_true, y_pred, zero_division=0
            ),

            "Recall Late": recall_score(
                y_true, y_pred, zero_division=0
            ),

            "F1 Late": f1_score(
                y_true, y_pred, zero_division=0
            ),

            "ROC AUC": roc_auc_score(
                y_true, y_prob
            ),

            "PR AUC": average_precision_score(
                y_true, y_prob
            )
        }

        results[model_name] = metrics

        print("\nMODEL:", model_name)

        for metric, value in metrics.items():

            if metric != "Model":

                print(f"{metric}: {value:.4f}")

        # Classification report

        report = classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["TIMELY", "LATE"],
            zero_division=0
        )

        report_path = (
            REPORT_DIR /
            f"{model_name.lower().replace(' ', '_')}_report.txt"
        )

        with open(
            report_path,
            "w",
            encoding="utf-8"
        ) as file:

            file.write(f"MODEL: {model_name}\n\n")

            file.write(report)

            file.write("\n\nMETRICS\n")

            file.write(
                json.dumps(metrics, indent=4)
            )

    return results


# ==========================================================
# 6. SAVE COMPARISON TABLE
# ==========================================================

def save_comparison(results):

    print_section("SAVING MODEL COMPARISON")

    comparison = pd.DataFrame(
        list(results.values())
    )

    comparison = comparison.sort_values(
        by="PR AUC",
        ascending=False
    )

    output_path = (
        REPORT_DIR /
        "evaluation_model_comparison.csv"
    )

    comparison.to_csv(
        output_path,
        index=False
    )

    print(comparison.to_string(index=False))

    print("\nComparison saved:", output_path)

    return comparison


# ==========================================================
# 7. CONFUSION MATRICES
# ==========================================================

def generate_confusion_matrices(datasets):

    print_section("GENERATING CONFUSION MATRICES")

    fig, axes = plt.subplots(
        2, 3,
        figsize=(17, 10)
    )

    axes = axes.flatten()

    for index, (model_name, df) in enumerate(
        datasets.items()
    ):

        cm = confusion_matrix(
            df["actual_target"],
            df["predicted_target"],
            labels=[0, 1]
        )

        sns.heatmap(
            cm,
            annot=True,
            fmt=",d",
            cmap="Blues",
            xticklabels=["TIMELY", "LATE"],
            yticklabels=["TIMELY", "LATE"],
            ax=axes[index]
        )

        axes[index].set_title(
            model_name
        )

        axes[index].set_xlabel(
            "Predicted Label"
        )

        axes[index].set_ylabel(
            "Actual Label"
        )

        print(
            f"{model_name} confusion matrix:\n{cm}"
        )

    axes[-1].axis("off")

    plt.suptitle(
        "Confusion Matrix Comparison",
        fontsize=17
    )

    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "confusion_matrix_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Confusion matrix graph saved.")


# ==========================================================
# 8. ROC CURVE
# ==========================================================

def generate_roc_curve(datasets):

    print_section("GENERATING ROC CURVES")

    plt.figure(figsize=(10, 7))

    for model_name, df in datasets.items():

        y_true = df["actual_target"]

        y_prob = df["late_probability"]

        fpr, tpr, _ = roc_curve(
            y_true,
            y_prob
        )

        auc = roc_auc_score(
            y_true,
            y_prob
        )

        plt.plot(
            fpr,
            tpr,
            label=f"{model_name} (AUC={auc:.3f})"
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    plt.xlabel("False Positive Rate")

    plt.ylabel("True Positive Rate")

    plt.title("ROC Curve Comparison")

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "roc_curve_comparison.png",
        dpi=300
    )

    plt.close()

    print("ROC curve saved.")


# ==========================================================
# 9. PRECISION-RECALL CURVE
# ==========================================================

def generate_pr_curve(datasets):

    print_section("GENERATING PRECISION-RECALL CURVES")

    plt.figure(figsize=(10, 7))

    for model_name, df in datasets.items():

        y_true = df["actual_target"]

        y_prob = df["late_probability"]

        precision, recall, _ = precision_recall_curve(
            y_true,
            y_prob
        )

        ap = average_precision_score(
            y_true,
            y_prob
        )

        plt.plot(
            recall,
            precision,
            label=f"{model_name} (AP={ap:.3f})"
        )

    plt.xlabel("Recall")

    plt.ylabel("Precision")

    plt.title("Precision-Recall Curve Comparison")

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "precision_recall_comparison.png",
        dpi=300
    )

    plt.close()

    print("Precision-Recall graph saved.")


# ==========================================================
# 10. METRIC COMPARISON GRAPHS
# ==========================================================

def generate_metric_graphs(comparison):

    print_section("GENERATING PERFORMANCE GRAPHS")

    metrics = [
        "Accuracy",
        "Balanced Accuracy",
        "Precision Late",
        "Recall Late",
        "F1 Late",
        "ROC AUC",
        "PR AUC"
    ]

    for metric in metrics:

        plt.figure(figsize=(11, 6))

        sns.barplot(
            data=comparison,
            x="Model",
            y=metric
        )

        plt.title(
            f"Model Comparison - {metric}"
        )

        plt.xlabel("Machine Learning Model")

        plt.ylabel(metric)

        plt.xticks(rotation=20)

        plt.ylim(0, 1)

        plt.tight_layout()

        filename = (
            metric.lower()
            .replace(" ", "_")
            + "_comparison.png"
        )

        plt.savefig(
            GRAPH_DIR / filename,
            dpi=300
        )

        plt.close()

    print("All metric comparison graphs saved.")


# ==========================================================
# 11. GENERATE FINAL EVALUATION REPORT
# ==========================================================

def generate_final_report(comparison, datasets):

    print_section("GENERATING FINAL EVALUATION REPORT")

    best_model = comparison.iloc[0]

    report_path = (
        REPORT_DIR /
        "final_evaluation_report.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "PROCRASTINATIONSENSE\n"
        )

        file.write(
            "PHASE 10: COMPARATIVE MODEL EVALUATION\n"
        )

        file.write("=" * 65 + "\n\n")

        file.write(
            f"Models evaluated: {len(datasets)}\n"
        )

        file.write(
            f"Common evaluation records: "
            f"{len(next(iter(datasets.values()))):,}\n\n"
        )

        file.write(
            "MODEL PERFORMANCE COMPARISON\n"
        )

        file.write("=" * 65 + "\n")

        file.write(
            comparison.to_string(index=False)
        )

        file.write("\n\n")

        file.write(
            "PROVISIONAL BEST MODEL\n"
        )

        file.write("=" * 65 + "\n")

        file.write(
            f"Model: {best_model['Model']}\n"
        )

        file.write(
            f"PR AUC: {best_model['PR AUC']:.4f}\n"
        )

        file.write(
            f"F1 Late: {best_model['F1 Late']:.4f}\n"
        )

        file.write(
            f"Recall Late: {best_model['Recall Late']:.4f}\n"
        )

        file.write("\n")

        file.write(
            "IMPORTANT METHODOLOGICAL LIMITATION\n"
        )

        file.write(
            "This evaluation concerns timely versus late "
            "submission among records with observed submissions. "
            "It does not establish predictive performance for "
            "non-submission cases.\n"
        )

        file.write(
            "\nModel selection is provisional and should be "
            "followed by validation and threshold analysis.\n"
        )

    print("Final report saved:", report_path)


# ==========================================================
# 12. MAIN EXECUTION
# ==========================================================

def main():

    print("\n")

    print("=" * 65)

    print("PROCRASTINATIONSENSE")

    print("PHASE 10: COMPARATIVE MODEL EVALUATION")

    print("=" * 65)

    datasets = load_predictions()

    aligned = align_predictions(datasets)

    results = evaluate_models(aligned)

    comparison = save_comparison(results)

    generate_confusion_matrices(aligned)

    generate_roc_curve(aligned)

    generate_pr_curve(aligned)

    generate_metric_graphs(comparison)

    generate_final_report(
        comparison,
        aligned
    )

    print_section(
        "PHASE 10 COMPLETED SUCCESSFULLY!"
    )

    print("\nGENERATED FILES:")

    print("1. outputs/evaluation/graphs/")

    print("2. outputs/evaluation/reports/")

    print(
        "3. evaluation_model_comparison.csv"
    )

    print(
        "\nNEXT PHASE: FINAL MODEL SELECTION"
    )

    print("=" * 65)


if __name__ == "__main__":

    main()
