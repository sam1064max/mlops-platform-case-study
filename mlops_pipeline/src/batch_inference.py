"""
Batch Inference Module
──────────────────────────────────────────────────────────────────────────────
Implements chunked, parallel batch inference that simulates the production
"Model-Sharded, Data-Parallel" architecture:
  1. Load model from MLflow Model Registry
  2. Apply feature selection (same features used in training)
  3. Score inference universe in configurable chunks
  4. Write results with model_id partitioning

In production (Databricks), this would use:
  - mlflow.pyfunc.spark_udf() for distributed Spark inference
  - Broadcast variables for model distribution to executors
  - Delta Lake MERGE for idempotent result writes
  - 150+ partitions of 5M records each per model
"""

import os
import time
from typing import Any, Optional

import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd

from src.feature_engineering import FeatureEngineeringPipeline
from src.utils import (
    get_model_type_category,
    load_parquet,
    logger,
    save_parquet,
    timer,
)


def run_batch_inference(
    inference_features: pd.DataFrame,
    feature_pipeline: FeatureEngineeringPipeline,
    training_results: dict[str, dict],
    model_registry: dict,
    config: dict,
) -> dict[str, pd.DataFrame]:
    """
    Run batch inference for all successfully trained models.

    Args:
        inference_features: Pre-computed inference features
        feature_pipeline: Fitted feature engineering pipeline
        training_results: Results from training (includes selected features)
        model_registry: Model registry config
        config: Pipeline configuration

    Returns:
        dict: Mapping of model_id → predictions DataFrame
    """
    inference_config = config["inference"]
    chunk_size = inference_config.get("chunk_size", 10000)
    include_probs = inference_config.get("include_probabilities", True)
    output_path = config["data"]["paths"]["inference_output"]

    # Get successfully trained models
    successful_models = {
        model_id: result
        for model_id, result in training_results.items()
        if result.get("status") == "success"
    }

    logger.info(
        f"[bold]Starting batch inference: "
        f"{len(successful_models)} models × "
        f"{len(inference_features):,} records[/]"
    )

    all_predictions = {}
    total_predictions = 0
    total_time = 0

    with timer(f"Batch Inference — {len(successful_models)} Models"):
        for idx, (model_id, result) in enumerate(successful_models.items(), 1):
            model_start = time.time()

            try:
                predictions = _score_single_model(
                    model_id=model_id,
                    run_id=result["run_id"],
                    model_type=result["model_type"],
                    selected_features=result["selected_features"],
                    inference_features=inference_features,
                    chunk_size=chunk_size,
                    include_probs=include_probs,
                )

                # Save results (partitioned by model_id in production)
                output_file = f"{output_path}{model_id}_predictions.parquet"
                save_parquet(
                    predictions, output_file,
                    f"Predictions ({model_id})",
                )

                all_predictions[model_id] = predictions
                num_preds = len(predictions)
                total_predictions += num_preds

                elapsed = time.time() - model_start
                total_time += elapsed
                throughput = num_preds / elapsed if elapsed > 0 else 0

                logger.info(
                    f"  [{idx}/{len(successful_models)}] "
                    f"[green]{model_id}[/]: {num_preds:,} predictions "
                    f"in {elapsed:.1f}s ({throughput:,.0f} rec/sec)"
                )

            except Exception as e:
                logger.error(
                    f"  [{idx}/{len(successful_models)}] "
                    f"[red]{model_id}[/]: Inference failed — {e}"
                )

    # ── Summary ──────────────────────────────────────────────────────────
    avg_throughput = (
        total_predictions / total_time if total_time > 0 else 0
    )
    logger.info(
        f"[bold]Inference complete:[/] "
        f"{total_predictions:,} total predictions, "
        f"{avg_throughput:,.0f} avg rec/sec"
    )

    # Generate inference summary
    _generate_inference_summary(all_predictions, output_path)

    return all_predictions


def _score_single_model(
    model_id: str,
    run_id: str,
    model_type: str,
    selected_features: list[str],
    inference_features: pd.DataFrame,
    chunk_size: int,
    include_probs: bool,
) -> pd.DataFrame:
    """
    Score the inference universe for a single model in chunks.

    This simulates the Spark partition-based scoring:
    each chunk = one Spark partition on one executor.
    """
    category = get_model_type_category(model_type)

    # Load model from MLflow (simulates broadcast variable in Spark)
    model_uri = f"runs:/{run_id}/model"
    model = mlflow.pyfunc.load_model(model_uri)

    # Select features (column pruning — only read what this model needs)
    available_features = [
        f for f in selected_features if f in inference_features.columns
    ]
    if not available_features:
        raise ValueError(
            f"No matching features found for model {model_id}. "
            f"Expected: {selected_features[:5]}..."
        )

    X_inference = inference_features[available_features].fillna(0)

    # ── Chunked Scoring ──────────────────────────────────────────────────
    # Simulates Spark partition-based parallel scoring
    n_rows = len(X_inference)
    n_chunks = (n_rows + chunk_size - 1) // chunk_size
    prediction_chunks = []

    for chunk_idx in range(n_chunks):
        start = chunk_idx * chunk_size
        end = min(start + chunk_size, n_rows)
        chunk = X_inference.iloc[start:end]

        chunk_result = _predict_chunk(
            model=model,
            chunk=chunk,
            category=category,
            include_probs=include_probs,
            model_id=model_id,
        )
        prediction_chunks.append(chunk_result)

    # Combine chunks
    predictions = pd.concat(prediction_chunks, ignore_index=True)
    return predictions


def _predict_chunk(
    model: Any,
    chunk: pd.DataFrame,
    category: str,
    include_probs: bool,
    model_id: str,
) -> pd.DataFrame:
    """Score a single chunk of data."""
    result = pd.DataFrame()
    result["model_id"] = model_id
    result["record_index"] = range(len(chunk))

    try:
        raw_predictions = model.predict(chunk)

        if category == "classifier":
            result["prediction"] = raw_predictions
            # For probability, we need the underlying model
            if include_probs:
                try:
                    unwrapped = model._model_impl
                    if hasattr(unwrapped, "predict_proba"):
                        probs = unwrapped.predict_proba(chunk)
                        if probs.ndim == 2 and probs.shape[1] >= 2:
                            result["probability"] = probs[:, 1]
                        else:
                            result["probability"] = probs.ravel()
                    else:
                        result["probability"] = raw_predictions.astype(float)
                except Exception:
                    result["probability"] = raw_predictions.astype(float)

        elif category == "regressor":
            result["prediction"] = raw_predictions

        elif category == "clusterer":
            result["cluster_id"] = raw_predictions

    except Exception as e:
        logger.warning(f"Chunk prediction failed for {model_id}: {e}")
        result["prediction"] = np.nan
        result["error"] = str(e)

    return result


def _generate_inference_summary(
    all_predictions: dict[str, pd.DataFrame],
    output_path: str,
) -> None:
    """Generate a summary report of inference results."""
    summary_rows = []

    for model_id, preds in all_predictions.items():
        row = {
            "model_id": model_id,
            "total_records": len(preds),
        }

        if "prediction" in preds.columns:
            row["prediction_mean"] = preds["prediction"].mean()
            row["prediction_std"] = preds["prediction"].std()
            row["prediction_min"] = preds["prediction"].min()
            row["prediction_max"] = preds["prediction"].max()

        if "probability" in preds.columns:
            row["prob_mean"] = preds["probability"].mean()
            row["prob_std"] = preds["probability"].std()

        if "cluster_id" in preds.columns:
            row["n_clusters"] = preds["cluster_id"].nunique()
            row["cluster_distribution"] = str(
                preds["cluster_id"].value_counts().to_dict()
            )

        if "error" in preds.columns:
            row["error_count"] = preds["error"].notna().sum()
        else:
            row["error_count"] = 0

        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    save_parquet(
        summary_df,
        f"{output_path}inference_summary.parquet",
        "Inference summary",
    )
