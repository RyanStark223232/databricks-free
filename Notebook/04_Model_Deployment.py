# Databricks notebook source
# MAGIC %pip install mlflow-skinny[databricks]

# COMMAND ----------

# MAGIC %md
# MAGIC ## Get Best Model

# COMMAND ----------

import mlflow

best_run = mlflow.search_runs(
    experiment_names=['/Workspace/Users/ryan5tark223232@gmail.com/experiements/gold_price_prediction'], 
    order_by=["metrics.rmse ASC"]).iloc[0]
model_uri = f"runs:/{best_run.run_id}/model"
loaded_model = mlflow.sklearn.load_model(model_uri)

# COMMAND ----------

# Register to Unity Catalog model registry
registered_model_name = "mlops_gold_price_predictor"

result = mlflow.register_model(
    model_uri=model_uri,
    name=registered_model_name
)


# COMMAND ----------

# MAGIC %md
# MAGIC ## Deployment

# COMMAND ----------

from mlflow.deployments import get_deploy_client

client = get_deploy_client("databricks")
endpoint_name = "mlops_gold_price_predictor"

try:
    endpoint_info = client.get_endpoint(endpoint=endpoint_name)
    prod_version = max([served_model["model_version"] for served_model in endpoint_info["served_models"]])
except:
    prod_version = 1
    
prod_version

# COMMAND ----------

from mlflow.deployments import get_deploy_client

deploy_client = get_deploy_client("databricks")
canary_version = result.version

served_models = [
    {
        "name": "prod_model",
        "model_name": 'workspace.default.mlops_gold_price_predictor',
        "model_version": str(prod_version),
        "workload_type": "CPU",
        "workload_size": "Small",
        "scale_to_zero_enabled": True
    },
    {
        "name": "canary_model",
        "model_name": 'workspace.default.mlops_gold_price_predictor',
        "model_version": str(canary_version),
        "workload_type": "CPU",
        "workload_size": "Small",
        "scale_to_zero_enabled": True
    }
]

traffic_config = {
    "routes": [
        {"served_model_name": "prod_model", "traffic_percentage": 90},
        {"served_model_name": "canary_model", "traffic_percentage": 10}
    ]
}

config = {
    "served_models": served_models,
    "traffic_config": traffic_config
}

# COMMAND ----------

from requests.exceptions import HTTPError

try:
    deploy_client.get_endpoint(endpoint_name)
    print(f"Endpoint '{endpoint_name}' exists. Updating it...")

    deploy_client.update_endpoint_config(endpoint=endpoint_name, config=config)

except:
    print(f"Endpoint '{endpoint_name}' not found. Creating it...")
    deploy_client.create_endpoint(name=endpoint_name, config=config)
