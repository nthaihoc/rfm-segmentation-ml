"""Tests for RFM computation and distribution transformation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.rfm_preprocessing import compute_rfm, transform_rfm


def _sample_transactions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "CustomerID": [101, 101, 102, None, 103],
            "InvoiceDate": [
                "2024-01-01",
                "2024-01-05",
                "2024-01-03",
                "2024-01-04",
                "2024-01-06",
            ],
            "InvoiceNo": ["INV1", "INV1", "INV2", "INV3", "INV4"],
            "Quantity": [2, 3, 1, 5, -1],
            "UnitPrice": [10.0, 20.0, 50.0, 10.0, 15.0],
        }
    )


def test_compute_rfm_filters_and_aggregates() -> None:
    """Missing CustomerID and non-positive rows should be excluded."""
    df = _sample_transactions()
    rfm = compute_rfm(df, frequency_agg="count", filter_positive_transactions=True)

    assert list(rfm.index) == [101, 102]
    assert rfm.loc[101, "Recency"] == 1
    assert rfm.loc[101, "Frequency"] == 2
    assert rfm.loc[101, "Monetary"] == pytest.approx(80.0)
    assert rfm.loc[102, "Recency"] == 3
    assert rfm.loc[102, "Frequency"] == 1
    assert rfm.loc[102, "Monetary"] == pytest.approx(50.0)


def test_compute_rfm_nunique_frequency() -> None:
    """frequency_agg='nunique' should count distinct invoices."""
    df = _sample_transactions()
    rfm = compute_rfm(df, frequency_agg="nunique", filter_positive_transactions=True)
    assert rfm.loc[101, "Frequency"] == 1


def test_transform_rfm_outputs_expected_columns() -> None:
    """Box-Cox + cube-root transform should preserve row count and 3 columns."""
    rfm_df = pd.DataFrame(
        {
            "Recency": [1, 3, 7, 15],
            "Frequency": [1, 2, 5, 10],
            "Monetary": [27.0, 64.0, 125.0, 216.0],
        },
        index=[101, 102, 103, 104],
    )
    transformed, lambdas = transform_rfm(rfm_df)

    assert list(transformed.columns) == ["Recency", "Frequency", "Monetary"]
    assert len(transformed) == 4
    assert np.allclose(transformed["Monetary"], [3.0, 4.0, 5.0, 6.0])
    assert set(lambdas.keys()) == {"Recency", "Frequency"}


def test_compute_rfm_missing_columns_raises() -> None:
    """Missing schema columns should raise ValueError."""
    bad_df = pd.DataFrame({"CustomerID": [1], "InvoiceDate": ["2024-01-01"]})
    with pytest.raises(ValueError, match="Missing required columns"):
        compute_rfm(bad_df)
