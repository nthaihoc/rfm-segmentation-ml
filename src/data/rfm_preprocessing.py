"""RFM metric computation and Box-Cox / cube-root feature transformation."""

from __future__ import annotations

import datetime

import numpy as np
import pandas as pd
from scipy import stats

from src.config import DataConfig
from src.utils.io import ensure_dir
from src.utils.logger import get_logger

logger = get_logger(__name__)

REQUIRED_COLUMNS = {
    "CustomerID",
    "InvoiceDate",
    "InvoiceNo",
    "Quantity",
    "UnitPrice",
}


def compute_rfm(
    df: pd.DataFrame,
    *,
    frequency_agg: str = "count",
    filter_positive_transactions: bool = True,
) -> pd.DataFrame:
    """Compute Recency, Frequency, and Monetary metrics per customer."""
    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if frequency_agg not in {"count", "nunique"}:
        raise ValueError(
            f"frequency_agg must be 'count' or 'nunique', got {frequency_agg!r}."
        )

    data = df.dropna(subset=["CustomerID"]).copy()
    data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"], errors="coerce")
    data = data.dropna(subset=["InvoiceDate"])

    if filter_positive_transactions:
        data = data[(data["Quantity"] > 0) & (data["UnitPrice"] > 0)].copy()

    if data.empty:
        raise ValueError("No valid transaction records remain after cleaning.")

    data["TotalPay"] = data["Quantity"] * data["UnitPrice"]
    reference_date = data["InvoiceDate"].max() + datetime.timedelta(days=1)

    grouped = data.groupby("CustomerID")
    recency = (reference_date - grouped["InvoiceDate"].max()).dt.days
    frequency = grouped["InvoiceNo"].agg(frequency_agg)
    monetary = grouped["TotalPay"].sum()

    rfm_df = pd.DataFrame(
        {
            "Recency": recency,
            "Frequency": frequency,
            "Monetary": monetary,
        }
    )
    return rfm_df


def _safe_boxcox(series: pd.Series, feature_name: str) -> tuple[np.ndarray, float]:
    """Apply Box-Cox transformation to a strictly positive numeric series."""
    values = series.to_numpy(dtype=float)
    if np.any(values <= 0):
        raise ValueError(
            f"Feature '{feature_name}' must be strictly positive for Box-Cox."
        )
    if np.allclose(values, values[0]):
        logger.warning(
            "Feature '%s' is constant; skipping Box-Cox and returning zeros.",
            feature_name,
        )
        return np.zeros_like(values, dtype=float), 1.0

    transformed, fitted_lambda = stats.boxcox(values)
    return transformed, float(fitted_lambda)


def transform_rfm(rfm_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Transform RFM features using Box-Cox (R, F) and cube root (M)."""
    recency_t, lambda_r = _safe_boxcox(rfm_df["Recency"], "Recency")
    frequency_t, lambda_f = _safe_boxcox(rfm_df["Frequency"], "Frequency")
    monetary_t = np.cbrt(rfm_df["Monetary"].to_numpy(dtype=float))

    transformed_df = pd.DataFrame(
        {
            "Recency": recency_t,
            "Frequency": frequency_t,
            "Monetary": monetary_t,
        },
        index=rfm_df.index,
    )
    lambdas = {"Recency": lambda_r, "Frequency": lambda_f}
    return transformed_df, lambdas


def run_ingestion(data_cfg: DataConfig) -> pd.DataFrame:
    """Load raw transactions, engineer RFM features, and persist processed CSV."""
    if not data_cfg.raw_path.is_file():
        raise FileNotFoundError(
            f"Raw dataset not found at '{data_cfg.raw_path}'. "
            "Place your transaction CSV there or update 'data.raw_path' in params.yaml."
        )

    logger.info("Loading raw dataset from %s", data_cfg.raw_path)
    raw_df = pd.read_csv(data_cfg.raw_path)

    rfm_df = compute_rfm(
        raw_df,
        frequency_agg=data_cfg.frequency_agg,
        filter_positive_transactions=data_cfg.filter_positive_transactions,
    )
    transformed_df, lambdas = transform_rfm(rfm_df)
    logger.info("Box-Cox lambdas fitted: %s", lambdas)

    ensure_dir(data_cfg.processed_path.parent)
    transformed_df.to_csv(data_cfg.processed_path, index=False)
    logger.info(
        "Saved %d transformed RFM customer records to %s",
        len(transformed_df),
        data_cfg.processed_path,
    )
    return transformed_df
