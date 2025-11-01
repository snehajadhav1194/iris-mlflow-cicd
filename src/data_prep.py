"""
Data preparation module for Iris classification
"""
import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import os


def load_data():
    """Load Iris dataset from sklearn"""
    print("📊 Loading Iris dataset...")
    
    iris = load_iris()
    
    df = pd.DataFrame(
        data=iris.data,
        columns=iris.feature_names
    )
    df['target'] = iris.target
    df['species'] = df['target'].map({
        0: 'setosa',
        1: 'versicolor', 
        2: 'virginica'
    })
    
    print(f"✅ Loaded {len(df)} samples with {len(df.columns)-2} features")
    return df


def save_data(df, filepath='data/iris.csv'):
    """Save dataset to CSV"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath, index=False)
    print(f"💾 Data saved to {filepath}")


def split_data(df, test_size=0.2, random_state=42):
    """Split data into train and test sets"""
    print(f"🔀 Splitting data (test_size={test_size})...")
    
    feature_cols = ['sepal length (cm)', 'sepal width (cm)', 
                    'petal length (cm)', 'petal width (cm)']
    X = df[feature_cols]
    y = df['target']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"✅ Train: {len(X_train)} samples, Test: {len(X_test)} samples")
    
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    df = load_data()
    print("\n📋 Dataset Info:")
    print(df.head())
    print("\n📊 Class Distribution:")
    print(df['species'].value_counts())
    
    save_data(df)
    X_train, X_test, y_train, y_test = split_data(df)