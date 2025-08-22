# Databricks notebook source
!pip install pytest requests

# COMMAND ----------

import os

dbutils.widgets.text("DBTOKEN", "None", "DBTOKEN Parameter")

os.environ['DATABRICKS_TOKEN'] = dbutils.widgets.get("DBTOKEN")
print(os.environ['DATABRICKS_TOKEN']) 

# COMMAND ----------

import os
import requests
import numpy as np
import pandas as pd
import json

def create_tf_serving_json(data):
    return {'inputs': {name: data[name].tolist() for name in data.keys()} if isinstance(data, dict) else data.tolist()}

def score_model(dataset):
    url = 'https://dbc-23c6049a-27f2.cloud.databricks.com/serving-endpoints/mlops_gold_price_predictor/invocations'
    headers = {'Authorization': f'Bearer {os.environ.get("DATABRICKS_TOKEN")}', 'Content-Type': 'application/json'}
    ds_dict = {'dataframe_split': dataset.to_dict(orient='split')} if isinstance(dataset, pd.DataFrame) else create_tf_serving_json(dataset)
    data_json = json.dumps(ds_dict, allow_nan=True)
    response = requests.request(method='POST', headers=headers, url=url, data=data_json)
    if response.status_code != 200:
        raise Exception(f'Request failed with status {response.status_code}, {response.text}')
    return response.json()

# COMMAND ----------

import unittest
import pandas as pd

class TestScoreModel(unittest.TestCase):
    def test_score_model_prediction(self):
        # Sample DataFrame input
        sample_df = pd.DataFrame([{
            "crude_wti_f_close_7d_avg": 80.91,
            "crude_brent_f_close_7d_avg": 83.36,
            "silver_f_close_7d_avg": 22.73,
            "natural_gas_f_close_7d_avg": 4.21,
            "corn_f_close_7d_avg": 599.14,
            "wheat_f_close_7d_avg": 754.67,
            "soybean_f_close_7d_avg": 1377.64,
            "copper_f_close_7d_avg": 4.43,
            "platinum_f_close_7d_avg": 963.14,
            "palladium_f_close_7d_avg": 1897.54
        }])

        # Call inference
        prediction = score_model(sample_df)
        print(f"✅ Prediction: {prediction}")

        # Assert prediction is not None or empty
        self.assertIsNotNone(prediction)
        self.assertTrue(len(prediction) > 0)

# Run the test
suite = unittest.TestLoader().loadTestsFromTestCase(TestScoreModel)
result = unittest.TextTestRunner().run(suite)

# If test passed, report success to Databricks task values
if result.wasSuccessful():
    dbutils.jobs.taskValues.set(key="success", value=True)
else:
    dbutils.jobs.taskValues.set(key="success", value=False)


# COMMAND ----------

# MAGIC %md
# MAGIC ## Or Spark UDF (but I run out of budget)

# COMMAND ----------

from pyspark.sql.functions import struct, udf
from pyspark.sql.types import DoubleType

# UDF wrapper around the score_model function
def predict_udf_wrapper(*cols):
    # Convert tuple of values into a one-row pandas DataFrame
    column_names = [
        "crude_wti_f_close_7d_avg", "crude_brent_f_close_7d_avg",
        "silver_f_close_7d_avg", "natural_gas_f_close_7d_avg",
        "corn_f_close_7d_avg", "wheat_f_close_7d_avg",
        "soybean_f_close_7d_avg", "copper_f_close_7d_avg",
        "platinum_f_close_7d_avg", "palladium_f_close_7d_avg"
    ]
    sample_df = pd.DataFrame([cols], columns=column_names)
    result = score_model(sample_df)
    return float(result[0])  # assuming single output

# Register as a Spark UDF
predict_udf = udf(predict_udf_wrapper, DoubleType())

# COMMAND ----------

# MAGIC %md
# MAGIC