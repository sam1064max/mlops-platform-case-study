"""
Model Training Module
──────────────────────────────────────────────────────────────────────────────
Orchestrates training of multiple models with:
  - Config-driven model parameterization
  - Hyperparameter optimization (random search, simulating Hyperopt)
  - MLflow experiment tracking (params, metrics, artifacts)
  - Model registration to MLflow Model Registry
  - Champion/Challenger comparison

In production (Databricks), this would use:
  - Hyperopt with SparkTrials for distributed Bayesian optimization
  - xgboost.spark for distributed XGBoost training
  - MLflow auto-logging with Unity Catalog integration
"""

import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from typing import Any, Optional

import mlflow
import mlflow.sklearn
import mlflow.xgboost
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    calinski_harabasz_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, KFold

from src.feature_engineering import FeatureEngineeringPipeline
from src.utils import (
    compute_data_hash,
    get_model_type_category,
    logger,
    timer,
)

warnings.filterwarnings("ignore", category=UserWarning)


def train_all_models(
    train_features: pd.DataFrame,
    train_df: pd.DataFrame,
    feature_pipeline: FeatureEngineeringPipeline,
    model_registry: dict,
    config: dict,
) -> dict[str, dict]:
    """
    Train all models defined in the model registry.

    Args:
        train_features: Transformed feature DataFrame
        train_df: Original training data (for targets)
        feature_pipeline: Fitted feature engineering pipeline
        model_registry: Model registry configuration
        config: Pipeline configuration

    Returns:
        dict: Mapping of model_id → training results
    """
    training_config = config["training"]
    models = model_registry["models"]
    results = {}

    # Set up MLflow
    mlflow_config = training_config["mlflow"]
    mlflow.set_tracking_uri(mlflow_config["tracking_uri"])
    mlflow.set_experiment(mlflow_config["experiment_name"])

    logger.info(
        f"[bold]Starting training pipeline: {len(models)} models[/]"
    )

    with timer(f"Model Training — {len(models)} Models"):
        # Process models in batches (simulates Databricks job batching)
        batch_size = training_config.get("batch_size", 5)
        for batch_start in range(0, len(models), batch_size):
            batch_end = min(batch_start + batch_size, len(models))
            batch = models[batch_start:batch_end]
            batch_num = (batch_start // batch_size) + 1
            total_batches = (len(models) + batch_size - 1) // batch_size

            logger.info(
                f"[bold cyan]Batch {batch_num}/{total_batches}:[/] "
                f"Training models {batch_start + 1}–{batch_end}"
            )

            for model_config in batch:
                result = _train_single_model(
                    model_config=model_config,
                    train_features=train_features,
                    train_df=train_df,
                    feature_pipeline=feature_pipeline,
                    training_config=training_config,
                    feature_config=config["features"],
                )
                results[model_config["model_id"]] = result

    # Summary
    successful = sum(1 for r in results.values() if r.get("status") == "success")
    failed = len(results) - successful
    logger.info(
        f"[bold]Training complete:[/] {successful} successful, {failed} failed"
    )

    return results


def _train_single_model(
    model_config: dict,
    train_features: pd.DataFrame,
    train_df: pd.DataFrame,
    feature_pipeline: FeatureEngineeringPipeline,
    training_config: dict,
    feature_config: dict,
) -> dict:
    """Train a single model with HPO and MLflow tracking."""
    model_id = model_config["model_id"]
    model_type = model_config["model_type"]
    target_col = model_config.get("target_column")
    category = get_model_type_category(model_type)

    try:
        with mlflow.start_run(run_name=model_id) as run:
            # Log model configuration
            mlflow.set_tags({
                "model_id": model_id,
                "model_type": model_type,
                "model_category": category,
                "description": model_config.get("description", ""),
            })

            # ── Feature Selection ────────────────────────────────────────
            target = train_df[target_col] if target_col else None
            max_features = feature_config["selection"]["max_features_per_model"]

            X_selected, selected_features = feature_pipeline.select_features(
                df=train_features,
                target=target,
                model_type=model_type,
                max_features=max_features,
            )

            mlflow.log_param("num_selected_features", len(selected_features))
            mlflow.log_param("selected_features", str(selected_features[:10]) + "...")

            # Fill remaining NaNs
            X_selected = X_selected.fillna(0)

            # ── Hyperparameter Optimization ──────────────────────────────
            hpo_config = training_config.get("hpo", {})
            hp_space = model_config.get("hyperparameter_space", {})
            max_trials = hpo_config.get("max_trials", 5)

            best_model, best_params, best_metrics = _run_hpo(
                X=X_selected,
                y=target,
                model_type=model_type,
                hp_space=hp_space,
                max_trials=max_trials,
                cv_folds=training_config.get("cv", {}).get("n_splits", 5),
                category=category,
            )

            # ── Log Results ──────────────────────────────────────────────
            mlflow.log_params(best_params)
            for metric_name, metric_value in best_metrics.items():
                mlflow.log_metric(metric_name, metric_value)

            # Log the model
            if "xgboost" in model_type:
                mlflow.xgboost.log_model(best_model, artifact_path="model")
            else:
                mlflow.sklearn.log_model(best_model, artifact_path="model")

            # Log data hash for reproducibility
            data_hash = compute_data_hash(X_selected)
            mlflow.log_param("training_data_hash", data_hash)
            mlflow.log_param("training_rows", len(X_selected))

            # ── Champion/Challenger ──────────────────────────────────────
            champion_config = training_config.get("champion_challenger", {})
            promotion_decision = _evaluate_champion_challenger(
                model_id=model_id,
                new_metrics=best_metrics,
                champion_config=champion_config,
                model_config=model_config,
                category=category,
            )
            mlflow.set_tag("promotion_decision", promotion_decision)

            # Register model
            model_uri = f"runs:/{run.info.run_id}/model"
            try:
                mv = mlflow.register_model(model_uri, model_id)
                logger.info(
                    f"  Registered model [cyan]{model_id}[/] version {mv.version}"
                )
            except Exception as e:
                logger.warning(f"  Model registration skipped: {e}")

            logger.info(
                f"  ✅ [green]{model_id}[/] — "
                f"Best metrics: {_format_metrics(best_metrics)} "
                f"— Decision: {promotion_decision}"
            )

            return {
                "status": "success",
                "run_id": run.info.run_id,
                "model_type": model_type,
                "best_params": best_params,
                "best_metrics": best_metrics,
                "selected_features": selected_features,
                "promotion_decision": promotion_decision,
            }

    except Exception as e:
        logger.error(f"  ❌ [red]{model_id}[/] — Failed: {e}")
        return {
            "status": "failed",
            "error": str(e),
            "model_type": model_type,
        }


def _run_hpo(
    X: pd.DataFrame,
    y: Optional[pd.Series],
    model_type: str,
    hp_space: dict,
    max_trials: int,
    cv_folds: int,
    category: str,
) -> tuple[Any, dict, dict]:
    """
    Run hyperparameter optimization via random search.

    In production, this would use Hyperopt with SparkTrials for
    distributed Bayesian optimization.
    """
    rng = np.random.RandomState(42)
    best_score = -np.inf
    best_model = None
    best_params = {}
    best_metrics = {}

    for trial in range(min(max_trials, _count_combinations(hp_space))):
        # Sample random hyperparameters
        params = {k: rng.choice(v) for k, v in hp_space.items()}

        # Ensure int types for integer params
        for k in ["max_depth", "n_estimators", "n_clusters", "n_init",
                   "max_iter", "min_child_weight", "min_child_samples",
                   "num_leaves"]:
            if k in params:
                params[k] = int(params[k])

        # Build model
        model = _create_model(model_type, params)

        # Evaluate
        if category == "clusterer":
            model.fit(X)
            metrics = _evaluate_clustering(model, X)
            score = metrics.get("silhouette_score", 0)
        else:
            metrics, fitted_model = _cross_validate(
                model, X, y, cv_folds, category
            )
            model = fitted_model
            if category == "classifier":
                score = metrics.get("roc_auc", 0)
            else:
                score = metrics.get("r2", 0)

        if score > best_score:
            best_score = score
            best_model = model
            best_params = params
            best_metrics = metrics

    return best_model, best_params, best_metrics


def _create_model(model_type: str, params: dict) -> Any:
    """Create a model instance from type string and parameters."""
    if model_type == "xgboost_classifier":
        import xgboost as xgb
        return xgb.XGBClassifier(
            **params,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=42,
            verbosity=0,
        )
    elif model_type == "xgboost_regressor":
        import xgboost as xgb
        return xgb.XGBRegressor(
            **params,
            random_state=42,
            verbosity=0,
        )
    elif model_type == "lightgbm_classifier":
        import lightgbm as lgb
        return lgb.LGBMClassifier(
            **params,
            random_state=42,
            verbose=-1,
        )
    elif model_type == "lightgbm_regressor":
        import lightgbm as lgb
        return lgb.LGBMRegressor(
            **params,
            random_state=42,
            verbose=-1,
        )
    elif model_type == "sklearn_kmeans":
        return KMeans(**params, random_state=42)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def _cross_validate(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    n_folds: int,
    category: str,
) -> tuple[dict, Any]:
    """Perform cross-validation and return averaged metrics + fitted model."""
    X_np = X.values
    y_np = y.values

    if category == "classifier":
        kf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    else:
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)

    fold_metrics = []

    for train_idx, val_idx in kf.split(X_np, y_np):
        X_train, X_val = X_np[train_idx], X_np[val_idx]
        y_train, y_val = y_np[train_idx], y_np[val_idx]

        model_clone = _clone_model(model)
        model_clone.fit(X_train, y_train)

        if category == "classifier":
            y_pred = model_clone.predict(X_val)
            y_prob = (
                model_clone.predict_proba(X_val)[:, 1]
                if hasattr(model_clone, "predict_proba")
                else y_pred
            )
            metrics = {
                "roc_auc": roc_auc_score(y_val, y_prob),
                "f1": f1_score(y_val, y_pred, zero_division=0),
                "precision": precision_score(y_val, y_pred, zero_division=0),
                "recall": recall_score(y_val, y_pred, zero_division=0),
                "accuracy": accuracy_score(y_val, y_pred),
            }
        else:
            y_pred = model_clone.predict(X_val)
            metrics = {
                "rmse": np.sqrt(mean_squared_error(y_val, y_pred)),
                "mae": mean_absolute_error(y_val, y_pred),
                "r2": r2_score(y_val, y_pred),
            }
        fold_metrics.append(metrics)

    # Average metrics across folds
    avg_metrics = {}
    for key in fold_metrics[0]:
        values = [fm[key] for fm in fold_metrics]
        avg_metrics[key] = float(np.mean(values))
        avg_metrics[f"{key}_std"] = float(np.std(values))

    # Fit final model on all data
    model.fit(X_np, y_np)
    return avg_metrics, model


def _evaluate_clustering(model: Any, X: pd.DataFrame) -> dict:
    """Evaluate clustering model quality."""
    labels = model.labels_
    n_clusters = len(set(labels))

    metrics = {"n_clusters": n_clusters}

    if n_clusters > 1 and n_clusters < len(X):
        try:
            # Use a sample for large datasets
            sample_size = min(10000, len(X))
            if len(X) > sample_size:
                idx = np.random.choice(len(X), sample_size, replace=False)
                X_sample = X.iloc[idx]
                labels_sample = labels[idx]
            else:
                X_sample = X
                labels_sample = labels

            metrics["silhouette_score"] = float(
                silhouette_score(X_sample, labels_sample)
            )
            metrics["calinski_harabasz"] = float(
                calinski_harabasz_score(X, labels)
            )
        except Exception as e:
            logger.warning(f"Clustering metrics failed: {e}")
            metrics["silhouette_score"] = 0.0

    metrics["inertia"] = float(model.inertia_)
    return metrics


def _evaluate_champion_challenger(
    model_id: str,
    new_metrics: dict,
    champion_config: dict,
    model_config: dict,
    category: str,
) -> str:
    """
    Decide whether the new model should be promoted.

    In production, this would compare against the current production model
    in MLflow Model Registry.
    """
    if not champion_config.get("enabled", False):
        return "auto_promoted"

    # Check minimum thresholds from model config
    thresholds = model_config.get("champion_threshold", {})
    for metric_key, min_value in thresholds.items():
        # Map threshold keys to metric names
        metric_name = metric_key.replace("_min", "")
        actual = new_metrics.get(metric_name)
        if actual is not None and actual < min_value:
            return f"rejected (min {metric_name}: {actual:.4f} < {min_value})"

    return "promoted"


def _clone_model(model: Any) -> Any:
    """Create a fresh copy of a model with the same parameters."""
    from sklearn.base import clone
    return clone(model)


def _count_combinations(hp_space: dict) -> int:
    """Count total hyperparameter combinations."""
    count = 1
    for values in hp_space.values():
        count *= len(values)
    return count


def _format_metrics(metrics: dict) -> str:
    """Format metrics dict for logging."""
    parts = []
    for k, v in metrics.items():
        if "_std" not in k and isinstance(v, float):
            parts.append(f"{k}={v:.4f}")
    return ", ".join(parts[:4])
