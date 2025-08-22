# Databricks notebook source
# MAGIC %pip install databricks-feature-engineering

# COMMAND ----------

from databricks.feature_engineering import FeatureEngineeringClient
from databricks.feature_store import feature_table
from pyspark.sql.functions import avg, lag, col
from pyspark.sql.window import Window

# COMMAND ----------

df_silver = spark.table("workspace.default.silver_mlops_demo")

# Define the 7-day window ordered by date
windowSpec = Window.orderBy("date").rowsBetween(-6, 0)

# List of all _close columns (prices only, excluding volume columns)
close_cols = [
    'crude_wti_f_close', 'crude_brent_f_close', 'gold_f_close', 'silver_f_close',
    'natural_gas_f_close', 'corn_f_close', 'wheat_f_close', 'soybean_f_close',
    'copper_f_close', 'platinum_f_close', 'palladium_f_close'
]

# Start with the date column
exprs = [col("date")]

# Add 7-day moving average expressions for each close price column
for c in close_cols:
    exprs.append(avg(col(c)).over(windowSpec).alias(c + "_7d_avg"))

# Build DataFrame with date + all moving averages
df_features = df_silver.select(*exprs)

# Drop rows with nulls (first 6 rows missing moving averages)
df_features = df_features.dropna()
display(df_features)

# COMMAND ----------

fe = FeatureEngineeringClient()

feature_table_name = "workspace.default.gold_price_features"

# Define features DataFrame excluding the label column
features_only_df = df_features.drop("gold_close_7d_avg_label")

fe.create_table(
    name=feature_table_name,
    primary_keys=["date"],
    features_df=features_only_df,
    description="7-day moving averages of commodities for modeling gold price"
)