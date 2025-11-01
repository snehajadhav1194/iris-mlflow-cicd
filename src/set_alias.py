"""Quick script to set model alias"""
import mlflow
from mlflow.tracking import MlflowClient


def set_alias(model_name, version, alias="champion"):
    mlflow.set_tracking_uri("file:./mlruns")
    client = MlflowClient()
    
    try:
        client.set_registered_model_alias(model_name, alias, version)
        print(f"✅ {model_name} v{version} → {alias}")
        print(f"   Load: mlflow.sklearn.load_model('models:/{model_name}@{alias}')")
    except Exception as e:
        print(f"❌ Error: {e}")


if __name__ == "__main__":
    # Change these values as needed
    set_alias(
        model_name="iris-random_forest",
        version=1,  # ← Change this to desired version
        alias="champion"
    )