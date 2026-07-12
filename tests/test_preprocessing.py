"""Unit tests for the data preprocessing module.
"""
import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_preprocessing import (
    load_dataset,
    fix_data_types,
    handle_missing,
    drop_irrelevant,
    encode_binary,
    encode_categorical,
    scale_features,
)
from src.utils import DATASET_PATH


@pytest.fixture
def raw_df():
    """Load raw dataset for testing."""
    return pd.read_csv(str(DATASET_PATH))


@pytest.fixture
def sample_df():
    """Create a minimal sample DataFrame for unit testing."""
    return pd.DataFrame({
        "customerID": ["001", "002", "003"],
        "gender": ["Male", "Female", "Male"],
        "SeniorCitizen": [0, 1, 0],
        "Partner": ["Yes", "No", "Yes"],
        "Dependents": ["No", "No", "Yes"],
        "tenure": [12, 24, 36],
        "PhoneService": ["Yes", "No", "Yes"],
        "MultipleLines": ["No", "No phone service", "Yes"],
        "InternetService": ["DSL", "Fiber optic", "No"],
        "OnlineSecurity": ["Yes", "No", "No internet service"],
        "OnlineBackup": ["No", "Yes", "No internet service"],
        "DeviceProtection": ["No", "No", "No internet service"],
        "TechSupport": ["Yes", "No", "No internet service"],
        "StreamingTV": ["No", "Yes", "No internet service"],
        "StreamingMovies": ["No", "No", "No internet service"],
        "Contract": ["Month-to-month", "One year", "Two year"],
        "PaperlessBilling": ["Yes", "No", "No"],
        "PaymentMethod": ["Electronic check", "Mailed check", "Bank transfer (automatic)"],
        "MonthlyCharges": [29.85, 56.95, 19.65],
        "TotalCharges": ["358.20", "1367.80", "707.40"],
        "Churn": ["No", "Yes", "No"],
    })


class TestLoadDataset:
    def test_load_succeeds(self, raw_df):
        assert raw_df is not None
        assert len(raw_df) > 0

    def test_load_has_expected_columns(self, raw_df):
        assert "Churn"in raw_df.columns
        assert "customerID"in raw_df.columns
        assert "tenure"in raw_df.columns

    def test_load_has_expected_rows(self, raw_df):
        assert len(raw_df) == 7043


class TestFixDataTypes:
    def test_total_charges_becomes_numeric(self, sample_df):
        result = fix_data_types(sample_df)
        assert result["TotalCharges"].dtype in [np.float64, np.float32]

    def test_does_not_modify_original(self, sample_df):
        original_dtype = sample_df["TotalCharges"].dtype
        fix_data_types(sample_df)
        assert sample_df["TotalCharges"].dtype == original_dtype


class TestHandleMissing:
    def test_no_nulls_after(self, sample_df):
        df = fix_data_types(sample_df)
        result = handle_missing(df)
        assert result.isnull().sum().sum() == 0


class TestDropIrrelevant:
    def test_drops_customer_id(self, sample_df):
        result = drop_irrelevant(sample_df)
        assert "customerID"not in result.columns

    def test_does_not_drop_other_columns(self, sample_df):
        result = drop_irrelevant(sample_df)
        assert "tenure"in result.columns
        assert "Churn"in result.columns


class TestEncodeBinary:
    def test_binary_columns_become_numeric(self, sample_df):
        result = encode_binary(sample_df)
        assert result["gender"].dtype in [np.int64, np.int32, np.float64]
        assert result["Partner"].dtype in [np.int64, np.int32, np.float64]

    def test_correct_mapping(self, sample_df):
        result = encode_binary(sample_df)
        assert result.loc[0, "gender"] == 1  # Male → 1
        assert result.loc[1, "gender"] == 0  # Female → 0
        assert result.loc[0, "Churn"] == 0   # No → 0
        assert result.loc[1, "Churn"] == 1   # Yes → 1


class TestEncodeCategorical:
    def test_no_object_columns_after(self, sample_df):
        df = encode_binary(sample_df)
        df = drop_irrelevant(df)
        result = encode_categorical(df)
        assert result.select_dtypes(include="object").shape[1] == 0

    def test_shape_increases(self, sample_df):
        df = encode_binary(sample_df)
        df = drop_irrelevant(df)
        original_cols = df.shape[1]
        result = encode_categorical(df)
        assert result.shape[1] >= original_cols


class TestScaleFeatures:
    def test_scaled_columns_have_zero_mean(self, sample_df):
        df = fix_data_types(sample_df)
        df = encode_binary(df)
        df = drop_irrelevant(df)
        df = encode_categorical(df)

        result, scaler = scale_features(df, fit=True)
        for col in ["tenure", "MonthlyCharges", "TotalCharges"]:
            if col in result.columns:
                assert abs(result[col].mean()) < 1e-10

    def test_returns_scaler(self, sample_df):
        df = fix_data_types(sample_df)
        df = encode_binary(df)
        _, scaler = scale_features(df, fit=True)
        assert scaler is not None
