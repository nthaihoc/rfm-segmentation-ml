"""Configuration loader and validation for the RFM segmentation pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DataConfig:
    """Configuration for raw data ingestion and RFM feature engineering."""

    raw_path: Path
    processed_path: Path
    frequency_agg: str = "count"
    filter_positive_transactions: bool = True


@dataclass(frozen=True)
class SparkConfig:
    """Configuration for Spark execution and storage mode."""

    app_name: str
    mode: str
    master: str
    hdfs_uri: str
    hdfs_input_path: str
    hdfs_parquet_path: str
    local_parquet_path: Path

    def resolve_input_uri(self, processed_csv: Path) -> str:
        """Return the Spark-readable URI for the processed RFM CSV."""
        if self.mode == "hdfs":
            return f"{self.hdfs_uri.rstrip('/')}/{self.hdfs_input_path.lstrip('/')}"
        return str(processed_csv)

    def resolve_parquet_uri(self) -> str:
        """Return the Spark-readable URI for the scaled Parquet dataset."""
        if self.mode == "hdfs":
            return f"{self.hdfs_uri.rstrip('/')}/{self.hdfs_parquet_path.lstrip('/')}"
        return str(self.local_parquet_path)


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for K-Means training."""

    k_min: int
    k_max: int
    seed: int
    features_col: str
    prediction_col: str
    models_dir: Path


@dataclass(frozen=True)
class EvaluationConfig:
    """Configuration for model evaluation outputs."""

    results_dir: Path
    scores_filename: str
    plot_filename: str
    profiles_filename: str


@dataclass(frozen=True)
class ProjectConfig:
    """Top-level configuration bundle for the pipeline."""

    data: DataConfig
    spark: SparkConfig
    model: ModelConfig
    evaluation: EvaluationConfig


def _validate_config(cfg: ProjectConfig) -> None:
    """Validate configuration values and invariants."""
    if cfg.data.frequency_agg not in {"count", "nunique"}:
        raise ValueError(
            "data.frequency_agg must be 'count' or 'nunique', "
            f"got {cfg.data.frequency_agg!r}."
        )
    if cfg.spark.mode not in {"local", "hdfs"}:
        raise ValueError(
            f"spark.mode must be 'local' or 'hdfs', got {cfg.spark.mode!r}."
        )
    if cfg.model.k_min < 2:
        raise ValueError(f"model.k_min must be >= 2, got {cfg.model.k_min}.")
    if cfg.model.k_max < cfg.model.k_min:
        raise ValueError(
            f"model.k_max ({cfg.model.k_max}) must be >= model.k_min "
            f"({cfg.model.k_min})."
        )


def load_config(config_path: str | Path = "params.yaml") -> ProjectConfig:
    """Load and validate pipeline configuration from a YAML file."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}

    data_raw = raw["data"]
    spark_raw = raw["spark"]
    model_raw = raw["model"]
    eval_raw = raw["evaluation"]

    cfg = ProjectConfig(
        data=DataConfig(
            raw_path=Path(data_raw["raw_path"]),
            processed_path=Path(data_raw["processed_path"]),
            frequency_agg=str(data_raw.get("frequency_agg", "count")),
            filter_positive_transactions=bool(
                data_raw.get("filter_positive_transactions", True)
            ),
        ),
        spark=SparkConfig(
            app_name=str(spark_raw["app_name"]),
            mode=str(spark_raw["mode"]),
            master=str(spark_raw["master"]),
            hdfs_uri=str(spark_raw["hdfs_uri"]),
            hdfs_input_path=str(spark_raw["hdfs_input_path"]),
            hdfs_parquet_path=str(spark_raw["hdfs_parquet_path"]),
            local_parquet_path=Path(spark_raw["local_parquet_path"]),
        ),
        model=ModelConfig(
            k_min=int(model_raw["k_min"]),
            k_max=int(model_raw["k_max"]),
            seed=int(model_raw["seed"]),
            features_col=str(model_raw["features_col"]),
            prediction_col=str(model_raw["prediction_col"]),
            models_dir=Path(model_raw["models_dir"]),
        ),
        evaluation=EvaluationConfig(
            results_dir=Path(eval_raw["results_dir"]),
            scores_filename=str(eval_raw["scores_filename"]),
            plot_filename=str(eval_raw["plot_filename"]),
            profiles_filename=str(eval_raw["profiles_filename"]),
        ),
    )
    _validate_config(cfg)
    return cfg
