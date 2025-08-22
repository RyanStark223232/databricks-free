# Databricks notebook source
from pyspark.sql import SparkSession
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.sql.functions import col, when, isnan, to_date, expr

# COMMAND ----------

file_path = "/Volumes/workspace/default/mlops_demo/Resources_Dataset.csv"
df_raw = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv(file_path)
)
display(df_raw)

# COMMAND ----------



# Original to readable name mapping
commodity_map = {
    "CL": "crude_wti",
    "BZ": "crude_brent",
    "GC": "gold",
    "SI": "silver",
    "NG": "natural_gas",
    "ZC": "corn",
    "ZW": "wheat",
    "ZS": "soybean",
    "HG": "copper",
    "PL": "platinum",
    "PA": "palladium"
}

# Rename columns
def rename_columns(columns):
    renamed = []
    for c in columns:
        if c == "Date":
            renamed.append("date")
        else:
            try:
                ticker, metric = c.split("=")
                metric = metric.lower()
                readable = commodity_map[ticker]
                renamed.append(f"{readable}_{metric}")
            except Exception:
                renamed.append(c.lower().replace("=", "_"))
    return renamed

# COMMAND ----------

renamed_columns = rename_columns(df_raw.columns)
df_bronze = df_raw.toDF(*renamed_columns)
df_bronze = df_bronze.withColumn("date", to_date(col("date"), "yyyy-MM-dd"))

display(df_bronze)

# COMMAND ----------

# Count total number of columns
total_columns = len(df_bronze.columns)

# Count nulls per row
df_silver = (
    df_bronze
    .withColumn("null_count", sum([when(col(c).isNull(), 1).otherwise(0) for c in df_bronze.columns]))
    .filter(col("null_count") <= 2)
    .drop("null_count")
    .dropna(how="all")  # Remove rows that are completely null (optional safety net)
    .filter(col("date").isNotNull())
)

df_silver = df_silver.fillna(0)

display(df_silver)

# COMMAND ----------

df_silver.write.format("delta").mode("overwrite").saveAsTable("workspace.default.silver_mlops_demo")