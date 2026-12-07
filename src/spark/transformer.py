"""Spark feature assembly and standardization pipeline."""

from __future__ import annotations

from pathlib import Path

from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import DataFrame, SparkSession

from src.config import SparkConfig
from src.utils.io import ensure_dir
from src.utils.logger import get_logger

logger = get_logger(__name__)


def create_spark_session(spark_cfg: SparkConfig) -> SparkSession:
    """Create a SparkSession configured for local or cluster execution."""
    logger.info(
        "Initializing SparkSession '%s' (mode=%s, master=%s)",
        spark_cfg.app_name,
        spark_cfg.mode,
        spark_cfg.master,
    )
    return (
        SparkSession.builder.appName(spark_cfg.app_name)
        .master(spark_cfg.master)
        .getOrCreate()
    )


def build_scaled_features(
    session: SparkSession,
    input_uri: str,
    output_parquet_uri: str,
    *,
    features_col: str = "scaled_features",
    mode: str = "local",
) -> DataFrame:
    """Read RFM CSV, assemble feature vectors, standardize, and write Parquet."""
    logger.info("Reading processed RFM CSV from %s", input_uri)
    df = session.read.options(header=True, inferSchema=True).csv(input_uri)

    feature_cols = list(df.columns)
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="raw_features")
    assembled = assembler.transform(df)

    scaler = StandardScaler(
        inputCol="raw_features",
        outputCol=features_col,
        withMean=True,
        withStd=True,
    )
    scaled_df = scaler.fit(assembled).transform(assembled)

    if mode == "local":
        ensure_dir(Path(output_parquet_uri).parent)

    scaled_df.write.mode("overwrite").parquet(output_parquet_uri)
    logger.info("Saved scaled Parquet dataset to %s", output_parquet_uri)
    return scaled_df
