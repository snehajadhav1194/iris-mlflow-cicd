"""View all model aliases"""
import mlflow
from mlflow.tracking import MlflowClient


def view_aliases():
    mlflow.set_tracking_uri("file:./mlruns")
    client = MlflowClient()
    
    print("\n" + "="*70)
    print("📦 MODELS AND ALIASES")
    print("="*70)
    
    models = client.search_registered_models()
    
    for model in models:
        print(f"\n📌 {model.name}")
        print("-" * 70)
        
        versions = client.search_model_versions(f"name='{model.name}'")
        versions = sorted(versions, key=lambda v: int(v.version), reverse=True)
        
        for v in versions:
            aliases = v.aliases if hasattr(v, 'aliases') and v.aliases else []
            status = "🏆" if aliases else "  "
            alias_str = f"[{', '.join(aliases)}]" if aliases else "[no alias]"
            print(f"{status} Version {v.version}: {alias_str}")


if __name__ == "__main__":
    view_aliases()