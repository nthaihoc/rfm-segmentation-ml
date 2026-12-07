"""Tests for configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import load_config


def test_load_default_params() -> None:
    """Default params.yaml should load and validate cleanly."""
    cfg = load_config("params.yaml")
    assert cfg.model.k_min == 2
    assert cfg.model.k_max == 9
    assert cfg.model.seed == 42
    assert cfg.spark.mode == "local"
    assert cfg.spark.resolve_input_uri(cfg.data.processed_path) == str(
        cfg.data.processed_path
    )


def test_invalid_k_range_raises(tmp_path: Path) -> None:
    """k_max < k_min should fail validation."""
    cfg_file = tmp_path / "bad_params.yaml"
    cfg_file.write_text(
        """
data:
  raw_path: "data/raw/a.csv"
  processed_path: "data/processed/b.csv"
spark:
  app_name: "test"
  mode: "local"
  master: "local[*]"
  hdfs_uri: "hdfs://localhost:9000"
  hdfs_input_path: "/a.csv"
  hdfs_parquet_path: "/b.parquet"
  local_parquet_path: "data/processed/b.parquet"
model:
  k_min: 5
  k_max: 3
  seed: 42
  features_col: "scaled_features"
  prediction_col: "prediction"
  models_dir: "artifacts/models"
evaluation:
  results_dir: "artifacts/results"
  scores_filename: "scores.json"
  plot_filename: "plot.png"
  profiles_filename: "profiles.csv"
""".strip(),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="k_max"):
        load_config(cfg_file)


def test_hdfs_uri_resolution() -> None:
    """SparkConfig should format HDFS URIs cleanly when mode is hdfs."""
    cfg = load_config("params.yaml")
    hdfs_cfg = type(cfg.spark)(
        app_name=cfg.spark.app_name,
        mode="hdfs",
        master="yarn",
        hdfs_uri="hdfs://localhost:9000/",
        hdfs_input_path="/nthaihoc/data/rfm.csv",
        hdfs_parquet_path="nthaihoc/data/rfm.parquet",
        local_parquet_path=cfg.spark.local_parquet_path,
    )
    assert hdfs_cfg.resolve_input_uri(Path("ignored.csv")) == (
        "hdfs://localhost:9000/nthaihoc/data/rfm.csv"
    )
    assert hdfs_cfg.resolve_parquet_uri() == (
        "hdfs://localhost:9000/nthaihoc/data/rfm.parquet"
    )
