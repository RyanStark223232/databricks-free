# Databricks notebook source
# MAGIC %pip install hyperopt
# MAGIC %pip install databricks-feature-engineering
# MAGIC %pip install mlflow-skinny[databricks]

# COMMAND ----------

from databricks.feature_engineering import FeatureEngineeringClient

feature_table_name = "workspace.default.gold_price_features"
fe = FeatureEngineeringClient()

# Read feature table
df_features = fe.read_table(name=feature_table_name)
display(df_features)

# COMMAND ----------

from sklearn.model_selection import train_test_split

pdf = df_features.toPandas()

label_col = "gold_f_close_7d_avg"
feature_cols = [c for c in pdf.columns if c.endswith("_7d_avg") and c != label_col]

X = pdf[feature_cols]
y = pdf[label_col]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# COMMAND ----------

import mlflow
import mlflow.sklearn
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from math import sqrt
from mlflow.models.signature import infer_signature

mlflow.set_experiment("/Workspace/Users/ryan5tark223232@gmail.com/experiements/gold_price_prediction")

def train_model(params):
    with mlflow.start_run(nested=True):
        # Convert alpha from log scale
        alpha = float(params["alpha"])

        # Train Ridge Regression model
        model = Ridge(alpha=alpha, random_state=42)
        model.fit(X_train, y_train)

        # Predict and evaluate
        preds = model.predict(X_test)
        rmse = sqrt(mean_squared_error(y_test, preds))

        # Log parameters and metrics
        signature = infer_signature(X_train, model.predict(X_train))

        mlflow.log_param("alpha", alpha)
        mlflow.log_metric("rmse", rmse)
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            signature=signature,
            input_example=X_train.iloc[:5]
        )

        return {"loss": rmse, "status": "ok"}


# COMMAND ----------

from hyperopt import fmin, tpe, hp, Trials

search_space = {
    "alpha": hp.loguniform("alpha", -5, 2),  # Roughly 1e-5 to 1e2
}

trials = Trials()

with mlflow.start_run(run_name="ridge_regression_gold_model_with_sig"):
    best_params = fmin(
        fn=train_model,
        space=search_space,
        algo=tpe.suggest,
        max_evals=5,
        trials=trials
    )

print("Best alpha value found:", best_params)

# COMMAND ----------

best_run = mlflow.search_runs(order_by=["metrics.rmse ASC"]).iloc[0]
model_uri = f"runs:/{best_run.run_id}/model"
loaded_model = mlflow.sklearn.load_model(model_uri)

# Show feature coefficients
for feature, coef in zip(feature_cols, loaded_model.coef_):
    print(f"{feature}: {coef:.4f}")