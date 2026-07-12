"""Model Evaluation Module — Stage 8
===================================
Provides functions for computing classification metrics,
confusion matrices, ROC curves, and classification reports.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
)

from src.utils import setup_logger

logger = setup_logger("model_evaluation")


def compute_metrics(y_true, y_pred, y_proba=None):
    """Compute standard classification metrics.

    Parameters
    ----------
    y_true : array-like
        True labels.
    y_pred : array-like
        Predicted labels.
    y_proba : array-like, optional
        Predicted probabilities for positive class.

    Returns
    -------
    dict
        {accuracy, precision, recall, f1, roc_auc}
    """
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }

    if y_proba is not None:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba))
    else:
        metrics["roc_auc"] = None

    return metrics


def get_confusion_matrix(y_true, y_pred):
    """Compute confusion matrix.

    Parameters
    ----------
    y_true : array-like
    y_pred : array-like

    Returns
    -------
    np.ndarray
        2×2 confusion matrix.
    """
    return confusion_matrix(y_true, y_pred)


def get_confusion_matrix_normalized(y_true, y_pred):
    """Compute row-normalized confusion matrix (proportions per actual class).

    Returns
    -------
    np.ndarray
        2×2 normalized confusion matrix.
    """
    cm = confusion_matrix(y_true, y_pred)
    return cm.astype(float) / cm.sum(axis=1)[:, np.newaxis]


def get_roc_curve_data(y_true, y_proba):
    """Compute ROC curve coordinates.

    Parameters
    ----------
    y_true : array-like
    y_proba : array-like
        Predicted probabilities for positive class.

    Returns
    -------
    dict
        {fpr, tpr, thresholds}
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_proba)
    return {"fpr": fpr, "tpr": tpr, "thresholds": thresholds}


def get_classification_report_dict(y_true, y_pred, target_names=None):
    """Get classification report as a dictionary.

    Parameters
    ----------
    y_true : array-like
    y_pred : array-like
    target_names : list, optional

    Returns
    -------
    dict
        Classification report as nested dict.
    """
    target_names = target_names or ["No Churn", "Churn"]
    return classification_report(y_true, y_pred, target_names=target_names, output_dict=True)


def get_classification_report_text(y_true, y_pred, target_names=None):
    """Get classification report as formatted text.

    Returns
    -------
    str
    """
    target_names = target_names or ["No Churn", "Churn"]
    return classification_report(y_true, y_pred, target_names=target_names)


def compare_models(results):
    """Create a comparison DataFrame from training results.

    Parameters
    ----------
    results : dict
        Output from model_training.train_all_models().

    Returns
    -------
    pd.DataFrame
        Comparison table with metrics for each model.
    """
    metrics_list = ["accuracy", "precision", "recall", "f1", "roc_auc"]

    comparison = {}
    for name, r in results.items():
        comparison[name] = {m: r[m] for m in metrics_list if m in r}

    df = pd.DataFrame(comparison).T
    df.index.name = "Model"
    df = df.sort_values("roc_auc", ascending=False)

    return df
