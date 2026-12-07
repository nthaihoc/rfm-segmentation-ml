"""Command-line runner for executing full or staged RFM segmentation pipeline."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from src.config import ProjectConfig, load_config
from src.utils.logger import get_logger

logger = get_logger(__name__)

STAGES = ("all", "ingest", "transform", "train", "evaluate")


def run_pipeline(cfg: ProjectConfig, stage: str = "all") -> None:
    """Execute the full pipeline or an individual stage."""
    if stage not in STAGES:
        raise ValueError(f"Unsupported stage {stage!r}. Expected one of {STAGES}.")

    if stage in {"all", "ingest"}:
        from src.data.rfm_preprocessing import run_ingestion

        logger.info("=== Stage 1: Data Ingestion & RFM Preprocessing ===")
        run_ingestion(cfg.data)

    if stage == "ingest":
        return

    from src.models.evaluator import evaluate_kmeans_models
    from src.models.trainer import train_kmeans_range
    from src.spark.transformer import build_scaled_features, create_spark_session

    session = create_spark_session(cfg.spark)
    try:
        input_uri = cfg.spark.resolve_input_uri(cfg.data.processed_path)
        parquet_uri = cfg.spark.resolve_parquet_uri()

        if stage in {"all", "transform"}:
            logger.info("=== Stage 2: Spark Feature Scaling ===")
            build_scaled_features(
                session=session,
                input_uri=input_uri,
                output_parquet_uri=parquet_uri,
                features_col=cfg.model.features_col,
                mode=cfg.spark.mode,
            )

        if stage in {"all", "train"}:
            logger.info("=== Stage 3: K-Means Training ===")
            train_kmeans_range(
                session=session,
                parquet_uri=parquet_uri,
                model_cfg=cfg.model,
            )

        if stage in {"all", "evaluate"}:
            logger.info("=== Stage 4: Model Evaluation ===")
            evaluate_kmeans_models(
                session=session,
                parquet_uri=parquet_uri,
                model_cfg=cfg.model,
                eval_cfg=cfg.evaluation,
            )
    finally:
        session.stop()
        logger.info("SparkSession stopped cleanly.")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run the RFM customer segmentation pipeline."
    )
    parser.add_argument(
        "--config",
        default="params.yaml",
        help="Path to the YAML configuration file (default: params.yaml).",
    )
    parser.add_argument(
        "--stage",
        default="all",
        choices=STAGES,
        help="Pipeline stage to execute (default: all).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint."""
    args = parse_args(argv)
    cfg = load_config(args.config)
    run_pipeline(cfg, stage=args.stage)


if __name__ == "__main__":
    main()
