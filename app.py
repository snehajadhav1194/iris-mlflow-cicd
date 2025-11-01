"""
Streamlit app with MLflow integration (Updated for Aliases)
"""
import streamlit as st
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from datetime import datetime


st.set_page_config(
    page_title="Iris Classifier with MLflow",
    page_icon="🌸",
    layout="wide"
)


@st.cache_resource
def load_model_from_mlflow(model_name="iris-random_forest", alias="champion"):
    """
    Load model from MLflow using alias (NEW METHOD)
    
    Args:
        model_name: Name of registered model
        alias: Model alias (champion, challenger, etc.)
    """
    try:
        mlflow.set_tracking_uri("file:./mlruns")
        
        # Load by alias (NEW WAY)
        model_uri = f"models:/{model_name}@{alias}"
        model = mlflow.sklearn.load_model(model_uri)
        
        # Get model metadata
        client = mlflow.tracking.MlflowClient()
        
        try:
            model_version = client.get_model_version_by_alias(model_name, alias)
            return model, model_version
        except:
            return model, None
            
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.info("Make sure you have:")
        st.code("1. python src/train.py", language="bash")
        st.code("2. python src/model_registry.py", language="bash")
        return None, None


def get_all_experiments():
    """Get all MLflow experiments"""
    try:
        mlflow.set_tracking_uri("file:./mlruns")
        client = mlflow.tracking.MlflowClient()
        experiment = client.get_experiment_by_name("iris-classification")
        
        if experiment is None:
            return None
        
        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["metrics.test_accuracy DESC"],
            max_results=10
        )
        
        data = []
        for run in runs:
            data.append({
                'Run ID': run.info.run_id[:8],
                'Model Type': run.data.params.get('model_type', 'N/A'),
                'Test Accuracy': f"{run.data.metrics.get('test_accuracy', 0):.4f}",
                'F1 Score': f"{run.data.metrics.get('test_f1', 0):.4f}",
                'Date': datetime.fromtimestamp(run.info.start_time/1000).strftime('%Y-%m-%d %H:%M')
            })
        
        return pd.DataFrame(data)
    except:
        return None


def main():
    st.title("🌸 Iris Flower Classifier")
    st.markdown("**Powered by MLflow with Model Aliases (Production-Ready)**")
    
    # Sidebar
    st.sidebar.header("📊 MLflow Integration")
    
    # Model selection
    model_name = st.sidebar.selectbox(
        "Select Model",
        ["iris-random_forest", "iris-logistic", "iris-svm"]
    )
    
    # Alias selection (NEW - replaces stage)
    alias = st.sidebar.selectbox(
        "Model Alias",
        ["champion", "challenger", "baseline"],
        help="Champion = Production model"
    )
    
    # Load model
    with st.spinner("Loading model from MLflow..."):
        model, model_version = load_model_from_mlflow(model_name, alias)
    
    if model is None:
        st.error("❌ No model found! Run training first")
        return
    
    # Display model info
    st.sidebar.success(f"✅ Model: {model_name}")
    if model_version:
        st.sidebar.info(f"📌 Version: {model_version.version}")
        st.sidebar.info(f"🏷️ Alias: {alias}")
        st.sidebar.info(f"🔗 Run: {model_version.run_id[:16]}...")
    
    # Tabs
    tab1, tab2, tab3 = st.tabs(["🔮 Prediction", "📊 Experiments", "ℹ️ About"])
    
    # TAB 1: Prediction
    with tab1:
        st.header("Make Predictions")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Input Features")
            sepal_length = st.slider("Sepal Length (cm)", 4.0, 8.0, 5.8, 0.1)
            sepal_width = st.slider("Sepal Width (cm)", 2.0, 4.5, 3.0, 0.1)
        
        with col2:
            st.subheader("‎")
            petal_length = st.slider("Petal Length (cm)", 1.0, 7.0, 4.0, 0.1)
            petal_width = st.slider("Petal Width (cm)", 0.1, 2.5, 1.2, 0.1)
        
        if st.button("🔮 Predict Species", type="primary", use_container_width=True):
            features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
            
            prediction = model.predict(features)[0]
            probabilities = model.predict_proba(features)[0]
            
            class_names = ['Setosa', 'Versicolor', 'Virginica']
            predicted_class = class_names[prediction]
            # Display results
            st.success(f"## 🌸 Predicted Species: **{predicted_class}**")
            
            # Show confidence scores
            st.subheader("Confidence Scores")
            
            cols = st.columns(3)
            for idx, (cls, prob) in enumerate(zip(class_names, probabilities)):
                with cols[idx]:
                    if idx == prediction:
                        st.metric(
                            label=f"🏆 {cls}",
                            value=f"{prob*100:.1f}%",
                            delta="Predicted"
                        )
                    else:
                        st.metric(
                            label=cls,
                            value=f"{prob*100:.1f}%"
                        )
            
            # Progress bars
            st.subheader("Probability Distribution")
            for cls, prob in zip(class_names, probabilities):
                st.progress(prob, text=f"{cls}: {prob*100:.1f}%")
            
            # Input summary
            with st.expander("📋 Input Summary"):
                input_df = pd.DataFrame({
                    'Feature': ['Sepal Length', 'Sepal Width', 'Petal Length', 'Petal Width'],
                    'Value (cm)': [sepal_length, sepal_width, petal_length, petal_width]
                })
                st.table(input_df)

    # TAB 2: Experiments
    with tab2:
        st.header("📊 MLflow Experiment Tracking")
        
        experiments_df = get_all_experiments()
        
        if experiments_df is not None:
            st.subheader("Recent Experiments")
            st.dataframe(experiments_df, use_container_width=True, hide_index=True)
            
            best_model = experiments_df.iloc[0]
            st.success(f"🏆 Best Model: {best_model['Model Type']} (Accuracy: {best_model['Test Accuracy']})")
            
            st.info("📊 View detailed metrics: http://localhost:5000")
            
            st.subheader("Model Performance Comparison")
            chart_data = experiments_df.copy()
            chart_data['Accuracy'] = chart_data['Test Accuracy'].astype(float)
            st.bar_chart(data=chart_data.set_index('Model Type')['Accuracy'], use_container_width=True)
        else:
            st.warning("No experiments found. Run training:")
            st.code("python src/train.py", language="bash")

    # TAB 3: About
    with tab3:
        st.header("About This Application")
        
        st.markdown("""
        ### 🌸 Iris Flower Classifier
        
        Production-ready MLOps pipeline with **complete CI/CD automation**.
        
        #### ✨ Features:
        - ✅ **MLflow Experiment Tracking** - Track all training runs
        - ✅ **Model Registry with Aliases** - Version control (NEW!)
        - ✅ **Automated CI/CD** - GitHub Actions pipeline
        - ✅ **Docker Containerization** - Consistent deployment
        - ✅ **Azure Cloud Hosting** - Production infrastructure
        - ✅ **Automated Testing** - pytest on every commit
        
        #### 🏗️ Architecture:
            Developer → GitHub → Actions → Tests → Train → Build → Deploy → Azure
    ```
            
            #### 🔄 Model Aliases (NEW):
            - **champion** - Production model (like old "Production" stage)
            - **challenger** - New model being tested (like old "Staging")
            - **baseline** - Reference model for comparison
            
            #### 📊 Technologies:
            - **ML:** scikit-learn
            - **Tracking:** MLflow 2.10+ (with aliases)
            - **Web:** Streamlit
            - **Container:** Docker
            - **Cloud:** Azure (ACR + App Service)
            - **CI/CD:** GitHub Actions
            
            #### 🚀 How to Use:
            1. Adjust sliders for flower measurements
            2. Click "Predict Species"
            3. View confidence scores
            4. Check "Experiments" tab for model comparison
            
            ---
            **Created with ❤️ using MLflow Aliases**
            """)
            
            if model_version:
                st.subheader("Current Model Details")
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Model Name", model_name)
                    st.metric("Version", model_version.version)
                with col2:
                    st.metric("Alias", alias)
                    st.metric("Run ID", model_version.run_id[:16] + "...")


    if __name__ == "__main__":
        main()