"""K-Means training across a range of cluster counts."""

from __future__ import annotations

from pyspark.ml.clustering import KMeans
from pyspark.sql import SparkSession

from src.config import ModelConfig
from src.utils.io import ensure_dir
from src.utils.logger import get_logger

logger = get_logger(__name__)


def train_kmeans_range(
    session: SparkSession,
    parquet_uri: str,
    model_cfg: ModelConfig,
) -> dict[int, str]:
    """Train K-Means models for k in [k_min, k_max] and persist each model."""
    logger.info("Loading scaled features from %s", parquet_uri)
    data = session.read.parquet(parquet_uri).cache()
    ensure_dir(model_cfg.models_dir)

    saved_paths: dict[int, str] = {}
    try:
        for k in range(model_cfg.k_min, model_cfg.k_max + 1):
            kmeans = KMeans(
                featuresCol=model_cfg.features_col,
                predictionCol=model_cfg.prediction_col,
                k=k,
                seed=model_cfg.seed,
            )
            model = kmeans.fit(data)
            model_path = model_cfg.models_dir / f"kmeans_k_{k}"
            model.write().overwrite().save(str(model_path))
            saved_paths[k] = str(model_path)
            logger.info("Trained and saved K-Means (k=%d) -> %s", k, model_path)
    finally:
        data.unpersist()

    return saved_paths
