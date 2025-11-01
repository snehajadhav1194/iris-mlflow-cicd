"""
Model training with MLflow experiment tracking (Updated for Aliases)
"""
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report
from mlflow.models.signature import infer_signature
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import os
import pickle
from data_prep import load_data, split_data


def setup_mlflow():
    """Setup MLflow tracking"""
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("iris-classification")
    
    print("✅ MLflow tracking setup complete")
    print(f"📊 Tracking URI: {mlflow.get_tracking_uri()}")
    print(f"🧪 Experiment: iris-classification")


def log_confusion_matrix(y_true, y_pred, run_id):
    """Create and log confusion matrix plot"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    os.makedirs('temp', exist_ok=True)
    filepath = f'temp/confusion_matrix_{run_id}.png'
    plt.savefig(filepath)
    mlflow.log_artifact(filepath)
    plt.close()
    
    print(f"📊 Confusion matrix logged")


def train_model(model_type='random_forest', **hyperparams):
    """
    Train model with MLflow tracking
    
    Args:
        model_type: Type of model ('random_forest', 'logistic', 'svm')
        **hyperparams: Model hyperparameters
    """
    print(f"\n{'='*60}")
    print(f"🚀 Training {model_type} model")
    print(f"{'='*60}")
    
    # Load and split data
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)
    
    # Start MLflow run
    with mlflow.start_run(run_name=model_type) as run:
        
        # Log dataset info
        mlflow.log_param("dataset_size", len(df))
        mlflow.log_param("train_size", len(X_train))
        mlflow.log_param("test_size", len(X_test))
        mlflow.log_param("n_features", X_train.shape[1])
        mlflow.log_param("n_classes", len(np.unique(y_train)))
        
        # Create model
        if model_type == 'random_forest':
            model = RandomForestClassifier(
                n_estimators=hyperparams.get('n_estimators', 100),
                max_depth=hyperparams.get('max_depth', None),
                min_samples_split=hyperparams.get('min_samples_split', 2),
                random_state=42
            )
        elif model_type == 'logistic':
            model = LogisticRegression(
                C=hyperparams.get('C', 1.0),
                max_iter=hyperparams.get('max_iter', 1000),
                random_state=42
            )
        elif model_type == 'svm':
            model = SVC(
                C=hyperparams.get('C', 1.0),
                kernel=hyperparams.get('kernel', 'rbf'),
                probability=True,
                random_state=42
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Log model type and hyperparameters
        mlflow.log_param("model_type", model_type)
        for param_name, param_value in hyperparams.items():
            mlflow.log_param(param_name, param_value)
        
        # Train model
        print("🏋️ Training model...")
        model.fit(X_train, y_train)
        
        # Make predictions
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        # Calculate metrics
        train_accuracy = accuracy_score(y_train, y_train_pred)
        test_accuracy = accuracy_score(y_test, y_test_pred)
        test_precision = precision_score(y_test, y_test_pred, average='weighted')
        test_recall = recall_score(y_test, y_test_pred, average='weighted')
        test_f1 = f1_score(y_test, y_test_pred, average='weighted')
        
        # Log metrics
        mlflow.log_metric("train_accuracy", train_accuracy)
        mlflow.log_metric("test_accuracy", test_accuracy)
        mlflow.log_metric("test_precision", test_precision)
        mlflow.log_metric("test_recall", test_recall)
        mlflow.log_metric("test_f1", test_f1)
        
        # Overfit score
        overfit_score = train_accuracy - test_accuracy
        mlflow.log_metric("overfit_score", overfit_score)
        
        # Log confusion matrix
        log_confusion_matrix(y_test, y_test_pred, run.info.run_id)
        
        # Infer model signature
        signature = infer_signature(X_train, model.predict(X_train))
        
        # Log model to MLflow (with signature)
        mlflow.sklearn.log_model(
            model, 
            "model",
            registered_model_name=f"iris-{model_type}",
            signature=signature,
            input_example=X_train.iloc[0:1]
        )
        
        # Save model locally
        os.makedirs('models', exist_ok=True)
        model_path = f'models/{model_type}_model.pkl'
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        
        # Print results
        print(f"\n📊 Results:")
        print(f"   Train Accuracy: {train_accuracy:.4f}")
        print(f"   Test Accuracy:  {test_accuracy:.4f}")
        print(f"   Precision:      {test_precision:.4f}")
        print(f"   Recall:         {test_recall:.4f}")
        print(f"   F1 Score:       {test_f1:.4f}")
        print(f"   Overfit Score:  {overfit_score:.4f}")
        
        if overfit_score > 0.1:
            print(f"   ⚠️  High overfitting detected!")
        else:
            print(f"   ✅ Good generalization")
        
        print(f"\n🔗 MLflow Run ID: {run.info.run_id}")
        print(f"📁 Model saved to: {model_path}")
        
        metrics = {
            'run_id': run.info.run_id,
            'train_accuracy': train_accuracy,
            'test_accuracy': test_accuracy,
            'precision': test_precision,
            'recall': test_recall,
            'f1': test_f1,
            'overfit_score': overfit_score
        }
        
        return model, metrics


def run_experiments():
    """Run multiple experiments with different models"""
    print("\n" + "="*60)
    print("🧪 RUNNING MLFLOW EXPERIMENTS")
    print("="*60)
    
    setup_mlflow()
    
    experiments = [
        # Random Forest experiments
        {'model_type': 'random_forest', 'params': {'n_estimators': 50, 'max_depth': 5}},
        {'model_type': 'random_forest', 'params': {'n_estimators': 100, 'max_depth': 10}},
        {'model_type': 'random_forest', 'params': {'n_estimators': 200, 'max_depth': None}},
        
        # Logistic Regression experiments
        {'model_type': 'logistic', 'params': {'C': 0.1}},
        {'model_type': 'logistic', 'params': {'C': 1.0}},
        {'model_type': 'logistic', 'params': {'C': 10.0}},
        
        # SVM experiments
        {'model_type': 'svm', 'params': {'C': 1.0, 'kernel': 'linear'}},
        {'model_type': 'svm', 'params': {'C': 1.0, 'kernel': 'rbf'}},
    ]
    
    results = []
    
    for i, exp in enumerate(experiments, 1):
        print(f"\n🧪 Experiment {i}/{len(experiments)}")
        model, metrics = train_model(
            model_type=exp['model_type'],
            **exp['params']
        )
        
        results.append({
            'model': exp['model_type'],
            'params': exp['params'],
            **metrics
        })
    
    # Summary
    print(f"\n{'='*60}")
    print("📊 EXPERIMENTS SUMMARY")
    print(f"{'='*60}")
    
    results_df = pd.DataFrame(results)
    print(results_df[['model', 'test_accuracy', 'test_f1', 'overfit_score']].to_string(index=False))
    
    # Best model
    best_idx = results_df['test_accuracy'].idxmax()
    best_model = results_df.iloc[best_idx]
    
    print(f"\n🏆 BEST MODEL:")
    print(f"   Type: {best_model['model']}")
    print(f"   Test Accuracy: {best_model['test_accuracy']:.4f}")
    print(f"   Run ID: {best_model['run_id']}")
    
    print(f"\n✅ All experiments complete!")
    print(f"📊 View results: mlflow ui")
    
    return results_df


if __name__ == "__main__":
    results = run_experiments()