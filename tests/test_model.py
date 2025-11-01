
"""Unit tests for model training"""
import pytest
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from data_prep import load_data, split_data
from sklearn.ensemble import RandomForestClassifier


def test_model_training():
    """Test model can be trained"""
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X_train, y_train)
    assert hasattr(model, 'classes_')


def test_model_accuracy():
    """Test model achieves minimum accuracy"""
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    test_acc = model.score(X_test, y_test)
    assert test_acc > 0.90


def test_prediction_shape():
    """Test prediction output shape"""
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)
    assert pred.shape == (30,)
    assert proba.shape == (30, 3)
```

**Save and close.**