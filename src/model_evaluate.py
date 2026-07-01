#evaluation.py

"accuracy, confusion matrix, ROC-AUC, classification report"

import matplotlib.pyplot as plt
import pandas as pd

from sklearn.metrics import classification_report,ConfusionMatrixDisplay, confusion_matrix
from sklearn.metrics import precision_score, recall_score,roc_auc_score,average_precision_score,precision_recall_curve

from src.utils import save_plot

def evaluate_model(model, X_test, y_test):

    y_pred = model.predict(X_test)

    y_prob = model.predict_proba(X_test)[:, 1]

    results = {

        "ROC_AUC":
            roc_auc_score(y_test, y_prob),

        "PR_AUC":
            average_precision_score(y_test, y_prob),

        "PREC":
            precision_score(y_test, y_pred),

        "REC":
            recall_score(y_test, y_pred)
    }

    return results

def get_classification_report(model, X_test, y_test):

    y_pred = model.predict(X_test)

    report = classification_report(
        y_test,
        y_pred,
        output_dict=True
    )

    #return pd.DataFrame(report).transpose()


def get_confusion_matrix(model, X_test, y_test):

    y_pred = model.predict(X_test)

    return confusion_matrix(y_test, y_pred)


def plot_model_comparison(model_detail, save=True):
    """
    Plot ROC-AUC, PR-AUC, Precision, and Recall for all models.
    """

    metrics = ["ROC_AUC", "PR_AUC", "PREC", "REC"]

    model_detail_plot = model_detail.set_index("Model")[metrics]

    ax = model_detail_plot.plot(
        kind="bar",
        figsize=(10, 6)
    )

    ax.set_title("Model Comparison Across Evaluation Metrics")
    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.legend(title="Metric")
    plt.xticks(rotation=0)
    plt.tight_layout()

    if save:
        save_plot("model_comparison_metrics.png")

    plt.show()


def plot_precision_recall_curves(trained_models, X_test, y_test, save=True):
    """
    Plot Precision-Recall curves for multiple trained models.
    """

    plt.figure(figsize=(8, 6))

    for model_name, model in trained_models.items():
        y_proba = model.predict_proba(X_test)[:, 1]

        precision, recall, _ = precision_recall_curve(
            y_test,
            y_proba
        )

        pr_auc = average_precision_score(
            y_test,
            y_proba
        )

        plt.plot(
            recall,
            precision,
            label=f"{model_name} (PR-AUC = {pr_auc:.3f})"
        )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve Comparison")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    if save:
        save_plot("precision_recall_curve.png")

    plt.show()


def plot_confusion_matrix(model, X_test, y_test, model_name="Random Forest", save=True):
    """
    Plot confusion matrix for the selected model.
    """

    y_pred = model.predict(X_test)

    disp = ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        display_labels=["Normal", "Fraud"],
        cmap="Blues",
        values_format="d"
    )

    disp.ax_.set_title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()

    if save:
        save_plot("confusion_matrix_random_forest.png")

    plt.show()