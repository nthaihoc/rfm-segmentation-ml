"""Evaluation of trained K-Means models via Silhouette score and profiling."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
from pyspark.ml.clustering import KMeansModel
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as spark_fn

from src.config import EvaluationConfig, ModelConfig
from src.utils.io import ensure_dir, save_json
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _build_cluster_profiles(
    predictions: DataFrame,
    prediction_col: str,
    output_csv: Path,
) -> None:
    """Summarize cluster counts and mean RFM transformed values to CSV."""
    rfm_cols = [
        col for col in ("Recency", "Frequency", "Monetary")
        if col in predictions.columns
    ]
    agg_exprs = [spark_fn.count("*").alias("customer_count")]
    for col_name in rfm_cols:
        agg_exprs.append(spark_fn.mean(col_name).alias(f"mean_{col_name.lower()}"))

    summary_df = (
        predictions.groupBy(prediction_col)
        .agg(*agg_exprs)
        .orderBy(prediction_col)
        .toPandas()
    )
    ensure_dir(output_csv.parent)
    summary_df.to_csv(output_csv, index=False)
    logger.info("Saved cluster profile summary to %s", output_csv)


def _plot_silhouette_curve(
    k_values: list[int],
    scores: list[float],
    output_path: Path,
) -> None:
    """Plot and save Silhouette scores across k values."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ensure_dir(output_path.parent)
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    ax.plot(k_values, scores, marker="o", linewidth=2.0)
    ax.set_title("Silhouette Scores of K-Means for Different k")
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Silhouette Score")
    ax.set_xticks(k_values)
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved Silhouette score plot to %s", output_path)


def evaluate_kmeans_models(
    session: SparkSession,
    parquet_uri: str,
    model_cfg: ModelConfig,
    eval_cfg: EvaluationConfig,
) -> dict[str, Any]:
    """Load saved K-Means models, compute Silhouette scores, and save artifacts."""
    logger.info("Loading scaled dataset for evaluation from %s", parquet_uri)
    data = session.read.parquet(parquet_uri).cache()
    evaluator = ClusteringEvaluator(
        predictionCol=model_cfg.prediction_col,
        featuresCol=model_cfg.features_col,
        metricName="silhouette",
        distanceMeasure="squaredEuclidean",
    )

    k_values: list[int] = []
    scores: list[float] = []
    scores_by_k: dict[str, float] = {}
    best_k: int | None = None
    best_score = float("-inf")
    best_predictions: DataFrame | None = None

    try:
        for k in range(model_cfg.k_min, model_cfg.k_max + 1):
            model_path = model_cfg.models_dir / f"kmeans_k_{k}"
            if not model_path.exists():
                raise FileNotFoundError(
                    f"Trained model not found at '{model_path}'. "
                    "Run the training stage before evaluation."
                )

            model = KMeansModel.load(str(model_path))
            predictions = model.transform(data)
            score = float(evaluator.evaluate(predictions))

            k_values.append(k)
            scores.append(score)
            scores_by_k[str(k)] = score
            logger.info("k=%d | Silhouette score = %.6f", k, score)

            if score > best_score:
                best_score = score
                best_k = k
                best_predictions = predictions

        results_dir = ensure_dir(eval_cfg.results_dir)
        payload: dict[str, Any] = {
            "best_k": best_k,
            "best_score": best_score,
            "scores": scores_by_k,
        }
        save_json(results_dir / eval_cfg.scores_filename, payload)
        _plot_silhouette_curve(k_values, scores, results_dir / eval_cfg.plot_filename)

        if best_predictions is not None:
            _build_cluster_profiles(
                best_predictions,
                model_cfg.prediction_col,
                results_dir / eval_cfg.profiles_filename,
            )
    finally:
        data.unpersist()

    return payload
