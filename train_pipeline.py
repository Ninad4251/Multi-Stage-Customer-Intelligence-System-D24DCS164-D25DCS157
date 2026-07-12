"""Training Pipeline — One-Command Model Training
================================================
Run: python train_pipeline.py

Executes the complete ML pipeline:
    1. Load & preprocess dataset
    2. Engineer features
    3. Split into train/test
    4. Train all 5 models
    5. Evaluate & compare
    6. Select best model (by ROC-AUC)
    7. Cross-validate best model
    8. Build customer intelligence report
    9. Save all artifacts to models/
"""
import sys
import os
import time

# Ensure project root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.utils import setup_logger, TARGET_COL, MODELS_DIR
from src.data_preprocessing import preprocess_pipeline
from src.feature_engineering import create_engineered_features, select_features, get_feature_importance
from src.model_training import (
    train_all_models,
    get_best_model,
    save_model,
    save_training_results,
    cross_validate,
    split_data,
)
from src.model_evaluation import compute_metrics, get_classification_report_text
from src.customer_intelligence import build_intelligence_report

import joblib

logger = setup_logger("train_pipeline")


def main():
    """Run the full training pipeline."""
    start_time = time.time()

    logger.info("="* 70)
    logger.info("MULTI-STAGE CUSTOMER INTELLIGENCE SYSTEM — TRAINING PIPELINE")
    logger.info("="* 70)

    # ── Stage 1: Preprocess ───────────────────────────────────────────────────
    logger.info("\n Stage 1/7: Data Preprocessing...")
    df_preprocessed, scaler, feature_cols_initial = preprocess_pipeline(save_artifacts=True)

    # ── Stage 2: Feature Engineering ──────────────────────────────────────────
    logger.info("\n Stage 2/7: Feature Engineering...")
    df_engineered = create_engineered_features(df_preprocessed)

    # Update feature columns after engineering
    feature_cols = [c for c in df_engineered.columns if c != TARGET_COL]

    # Save updated feature columns
    from src.utils import FEATURE_COLS_PATH
    joblib.dump(feature_cols, str(FEATURE_COLS_PATH))
    logger.info(f"Updated feature columns ({len(feature_cols)}) saved.")

    # Feature importance ranking
    X_all = df_engineered.drop(TARGET_COL, axis=1)
    y_all = df_engineered[TARGET_COL]
    importance_df, top_features = select_features(X_all, y_all, n_top=15)

    # Save importance data for dashboard
    importance_df.to_csv(str(MODELS_DIR / "feature_importance.csv"), index=False)

    # ── Stage 3: Train/Test Split ─────────────────────────────────────────────
    logger.info("\n  Stage 3/7: Dataset Splitting...")
    X_train, X_test, y_train, y_test = split_data(df_engineered)

    # ── Stage 4: Train All Models ─────────────────────────────────────────────
    logger.info("\n Stage 4/7: Training Models...")
    results = train_all_models(X_train, y_train, X_test, y_test)

    # ── Stage 5: Evaluate & Select Best ───────────────────────────────────────
    logger.info("\n Stage 5/7: Model Evaluation...")
    best_name, best_result = get_best_model(results, metric="roc_auc")

    # Print classification report
    report = get_classification_report_text(y_test, best_result["y_pred"])
    logger.info(f"\nClassification Report — {best_name}:\n{report}")

    # Save training results for dashboard
    save_training_results(results)

    # Save the best model
    save_model(best_result["model"])

    # Save feature importance from best model
    if hasattr(best_result["model"], "feature_importances_"):
        best_importance = get_feature_importance(
            best_result["model"], X_train.columns.tolist()
        )
        best_importance.to_csv(str(MODELS_DIR / "best_model_importance.csv"), index=False)

    # ── Stage 6: Cross-Validation ─────────────────────────────────────────────
    logger.info("\n Stage 6/7: Cross-Validation...")
    cv_scores = cross_validate(best_result["model"], X_all, y_all, cv=5)

    # Save CV scores
    joblib.dump(cv_scores, str(MODELS_DIR / "cv_scores.pkl"))

    # ── Stage 7: Customer Intelligence Report ─────────────────────────────────
    logger.info("\n Stage 7/7: Building Intelligence Report...")
    df_intel = build_intelligence_report(
        df_engineered, best_result["model"], feature_cols
    )

    # Save intelligence report
    intel_path = MODELS_DIR / "intelligence_report.csv"
    df_intel.to_csv(str(intel_path), index=False)
    logger.info(f"Intelligence report saved → {intel_path}")

    # ── Summary ───────────────────────────────────────────────────────────────
    elapsed = time.time() - start_time

    logger.info("\n"+ "="* 70)
    logger.info("TRAINING PIPELINE COMPLETE")
    logger.info("="* 70)
    logger.info(f"Best Model       : {best_name}")
    logger.info(f"ROC-AUC          : {best_result['roc_auc']:.4f}")
    logger.info(f"Accuracy         : {best_result['accuracy']:.4f}")
    logger.info(f"F1 Score         : {best_result['f1']:.4f}")
    logger.info(f"CV Mean AUC      : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    logger.info(f"Total Features   : {len(feature_cols)}")
    logger.info(f"Customers        : {len(df_engineered):,}")
    logger.info(f"Time Elapsed     : {elapsed:.1f}s")
    logger.info(f"Artifacts Dir    : {MODELS_DIR}")
    logger.info("="* 70)

    print(f"\n[Success] Training complete! Best model: {best_name} (AUC={best_result['roc_auc']:.4f})")
    print(f"Run the dashboard: streamlit run streamlit_app/app.py")

    return results, best_name


if __name__ == "__main__":
    main()
