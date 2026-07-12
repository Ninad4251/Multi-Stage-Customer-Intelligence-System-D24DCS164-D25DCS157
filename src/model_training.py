"""Model Training Module — Stage 7
================================
Trains multiple classification models, compares them, and persists
the best model based on ROC-AUC score.

Models:
    1. Logistic Regression
    2. Decision Tree
    3. Random Forest
    4. Gradient Boosting
    5. XGBoost
"""
import joblib
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

from src.utils import (
    TARGET_COL,
    BEST_MODEL_PATH,
    TRAINING_RESULTS_PATH,
    setup_logger,
)

logger = setup_logger("model_training")


def get_models():
    """Return a dictionary of model instances to train.

    Returns
    -------
    dict
        {model_name: model_instance}
    """
    models = {
        "Logistic Regression": LogisticRegression(
            random_state=42, solver="liblinear", max_iter=1000
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=42, max_depth=6),
        "Random Forest": RandomForestClassifier(
            random_state=42, n_estimators=200, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            random_state=42, n_estimators=200
        ),
    }

    if HAS_XGBOOST:
        models["XGBoost"] = XGBClassifier(
            random_state=42, eval_metric="logloss", verbosity=0
        )
    else:
        logger.warning("XGBoost not installed. Skipping XGBoost model.")

    return models


def train_all_models(X_train, y_train, X_test, y_test):
    """Train all models and compute evaluation metrics on the test set.

    Parameters
    ----------
    X_train, y_train : training data
    X_test, y_test : test data

    Returns
    -------
    dict
        {model_name: {accuracy, precision, recall, f1, roc_auc, model, y_pred, y_proba}}
    """
    models = get_models()
    results = {}

    logger.info("="* 70)
    logger.info("MODEL TRAINING — START")
    logger.info("="* 70)
    logger.info(
        f"{'Model':<22} {'Accuracy':>9} {'Precision':>10} {'Recall':>7} "f"{'F1':>7} {'ROC-AUC':>8}")
    logger.info("-"* 70)

    for name, model in models.items():
        logger.info(f"Training {name}...")
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, y_proba),
            "model": model,
            "y_pred": y_pred,
            "y_proba": y_proba,
        }
        results[name] = metrics

        logger.info(
            f"{name:<22} {metrics['accuracy']:>9.4f} {metrics['precision']:>10.4f} "f"{metrics['recall']:>7.4f} {metrics['f1']:>7.4f} {metrics['roc_auc']:>8.4f}")

    logger.info("="* 70)
    logger.info("MODEL TRAINING — COMPLETE")
    logger.info("="* 70)

    return results


def get_best_model(results, metric="roc_auc"):
    """Select the best model based on a given metric.

    Parameters
    ----------
    results : dict
        Output from train_all_models().
    metric : str
        Metric to optimize (default: roc_auc).

    Returns
    -------
    tuple[str, dict]
        (best_model_name, best_model_results_dict)
    """
    best_name = max(results, key=lambda k: results[k][metric])
    best = results[best_name]

    logger.info(f"Best model by {metric}: {best_name} ({metric}={best[metric]:.4f})")

    return best_name, best


def save_model(model, path=None):
    """Persist a trained model to disk using joblib.

    Parameters
    ----------
    model : sklearn estimator
        Trained model to save.
    path : str or Path, optional
        Save path. Defaults to BEST_MODEL_PATH.
    """
    path = path or BEST_MODEL_PATH
    joblib.dump(model, str(path))
    logger.info(f"Model saved → {path}")


def load_model(path=None):
    """Load a trained model from disk.

    Parameters
    ----------
    path : str or Path, optional
        Model path. Defaults to BEST_MODEL_PATH.

    Returns
    -------
    sklearn estimator
        Loaded model.
    """
    path = path or BEST_MODEL_PATH
    model = joblib.load(str(path))
    logger.info(f"Model loaded ← {path}")
    return model


def save_training_results(results):
    """Save training results (metrics only, not model objects) for dashboard use.

    Parameters
    ----------
    results : dict
        Output from train_all_models().
    """# Store only serialisable data (not model objects or numpy arrays)
    serialisable = {}
    for name, metrics in results.items():
        serialisable[name] = {
            k: v for k, v in metrics.items()
            if k not in ("model", "y_pred", "y_proba")
        }

    joblib.dump(serialisable, str(TRAINING_RESULTS_PATH))
    logger.info(f"Training results saved → {TRAINING_RESULTS_PATH}")


def cross_validate(model, X, y, cv=5, scoring="roc_auc"):
    """Run stratified k-fold cross-validation.

    Parameters
    ----------
    model : sklearn estimator
    X : pd.DataFrame
    y : pd.Series
    cv : int
        Number of folds.
    scoring : str
        Scoring metric.

    Returns
    -------
    np.ndarray
        Array of scores for each fold.
    """
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=skf, scoring=scoring)

    logger.info(f"{cv}-Fold Cross-Validation ({scoring}):")
    for i, s in enumerate(scores, 1):
        logger.info(f"Fold {i}: {s:.4f}")
    logger.info(f"Mean: {scores.mean():.4f} ± {scores.std():.4f}")

    return scores


def split_data(df, test_size=0.2, random_state=42):
    """Split DataFrame into train/test sets with stratification on the target.

    Parameters
    ----------
    df : pd.DataFrame
        Full DataFrame with target column.
    test_size : float
    random_state : int

    Returns
    -------
    tuple
        (X_train, X_test, y_train, y_test)
    """
    X = df.drop(TARGET_COL, axis=1)
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    logger.info(f"Data split — Train: {len(X_train):,}  Test: {len(X_test):,}")
    logger.info(f"Train churn rate: {y_train.mean() * 100:.1f}%")
    logger.info(f"Test  churn rate: {y_test.mean() * 100:.1f}%")

    return X_train, X_test, y_train, y_test
