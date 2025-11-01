"""
MLflow Model Registry management with Aliases (NEW METHOD)
"""
import mlflow
from mlflow.tracking import MlflowClient
import pandas as pd


def setup_client():
    """Setup MLflow client"""
    mlflow.set_tracking_uri("file:./mlruns")
    client = MlflowClient()
    return client


def list_registered_models():
    """List all registered models with their aliases"""
    client = setup_client()
    
    print("\n📦 REGISTERED MODELS")
    print("="*70)
    
    try:
        models = client.search_registered_models()
        
        if not models:
            print("❌ No registered models found!")
            print("\nRun training first:")
            print("   python src/train.py")
            return
        
        for model in models:
            print(f"\n📌 Model: {model.name}")
            print("-" * 70)
            
            # Get all versions
            versions = client.search_model_versions(f"name='{model.name}'")
            versions = sorted(versions, key=lambda v: int(v.version), reverse=True)
            
            for version in versions:
                aliases = version.aliases if hasattr(version, 'aliases') and version.aliases else []
                
                status = "🏆 " if aliases else "   "
                alias_str = f"[{', '.join(aliases)}]" if aliases else "[no alias]"
                
                print(f"{status}Version {version.version}: {alias_str}")
                
                if aliases:
                    print(f"      ✅ Load: mlflow.sklearn.load_model('models:/{model.name}@{aliases[0]}')")
        
        print("\n" + "="*70)
                
    except Exception as e:
        print(f"Error: {e}")


def get_best_model(metric_name='test_accuracy'):
    """Find best model based on a metric"""
    client = setup_client()
    
    experiment = client.get_experiment_by_name("iris-classification")
    
    if not experiment:
        print("❌ Experiment 'iris-classification' not found!")
        return None, None, None, None
    
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"metrics.{metric_name} > 0",
        order_by=[f"metrics.{metric_name} DESC"],
        max_results=1
    )
    
    if not runs:
        print("No runs found!")
        return None, None, None, None
    
    best_run = runs[0]
    run_id = best_run.info.run_id
    model_type = best_run.data.params.get('model_type', 'unknown')
    model_name = f"iris-{model_type}"
    
    # Get model version
    try:
        versions = client.search_model_versions(f"name='{model_name}' and run_id='{run_id}'")
        version = versions[0].version if versions else None
    except:
        version = None
    
    print(f"\n🏆 BEST MODEL (by {metric_name})")
    print("="*70)
    print(f"Run ID: {run_id}")
    print(f"Model Name: {model_name}")
    print(f"Model Type: {model_type}")
    print(f"Version: {version}")
    print(f"{metric_name}: {best_run.data.metrics.get(metric_name):.4f}")
    
    return run_id, model_name, version, best_run.data.metrics.get(metric_name)


def set_model_alias(model_name, version, alias="champion"):
    """
    Set alias for a model version (NEW METHOD - replaces stages)
    
    Args:
        model_name: e.g., "iris-random_forest"
        version: Version number
        alias: Alias name (e.g., "champion", "challenger")
    """
    client = setup_client()
    
    try:
        client.set_registered_model_alias(
            name=model_name,
            alias=alias,
            version=version
        )
        
        print(f"\n✅ Model '{model_name}' version {version} set as '{alias}'")
        print(f"   Load with: mlflow.sklearn.load_model('models:/{model_name}@{alias}')")
        
    except Exception as e:
        print(f"❌ Error setting alias: {e}")


def promote_best_model_to_champion():
    """Find best model and set it as champion"""
    print("\n" + "="*70)
    print("🚀 PROMOTING BEST MODEL TO CHAMPION")
    print("="*70)
    
    run_id, model_name, version, accuracy = get_best_model('test_accuracy')
    
    if not version:
        print("❌ No model version found to promote")
        return
    
    # Set as champion
    set_model_alias(model_name, version, alias="champion")
    
    print(f"\n🎉 Success! Model is now serving as 'champion'")


def compare_all_models():
    """Compare all model versions"""
    client = setup_client()
    experiment = client.get_experiment_by_name("iris-classification")
    
    if not experiment:
        print("❌ Experiment not found!")
        return None
    
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["metrics.test_accuracy DESC"]
    )
    
    print(f"\n📊 MODEL COMPARISON")
    print("="*80)
    
    data = []
    for run in runs:
        data.append({
            'run_id': run.info.run_id[:8],
            'model_type': run.data.params.get('model_type', 'N/A'),
            'test_accuracy': f"{run.data.metrics.get('test_accuracy', 0):.4f}",
            'test_f1': f"{run.data.metrics.get('test_f1', 0):.4f}",
            'overfit': f"{run.data.metrics.get('overfit_score', 0):.4f}",
        })
    
    df = pd.DataFrame(data)
    print(df.to_string(index=False))
    
    return df


if __name__ == "__main__":
    # List all models
    list_registered_models()
    
    # Promote best to champion
    promote_best_model_to_champion()
    
    # Compare all
    compare_all_models()