
```python
"""Unit tests for data preparation"""
import pytest
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from data_prep import load_data, split_data


def test_load_data():
    """Test data loading"""
    df = load_data()
    assert len(df) == 150
    assert len(df.columns) == 6
    assert df.isnull().sum().sum() == 0


def test_split_data():
    """Test data splitting"""
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)
    assert len(X_train) == 120
    assert len(X_test) == 30
    assert X_train.shape[1] == 4


def test_reproducibility():
    """Test reproducibility with same random_state"""
    df = load_data()
    X_train1, X_test1, y_train1, y_test1 = split_data(df, random_state=42)
    X_train2, X_test2, y_train2, y_test2 = split_data(df, random_state=42)
    assert X_train1.equals(X_train2)