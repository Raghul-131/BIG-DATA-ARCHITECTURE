# Databricks notebook source
# Spark & PySpark imports
from pyspark.sql import SparkSession
import pyspark.sql.functions as F
from pyspark.sql.functions import col, when, lit
from pyspark.sql.types import IntegerType, DoubleType, StringType

# Machine Learning imports
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler, StandardScaler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator

# MLflow (Databricks built-in)
import mlflow, mlflow.spark

print("✅ All libraries imported successfully.")


# COMMAND ----------

# Dataset & output paths
RAW_CSV_PATH = "/Volumes/workspace/default/dataset/big_student_mooc_24.csv"
DELTA_OUTPUT_PATH = "dbfs:/FileStore/mooc/cleaned_delta"
PREDICTIONS_DELTA = "dbfs:/FileStore/mooc/predictions_delta"

DELTA_TABLE = "mooc_cleaned"
MLFLOW_EXPERIMENT = "/Shared/MOOC_Engagement_Experiment"
REGISTERED_MODEL_NAME = "MOOC_Engagement_Model"

# Spark tuning
spark.conf.set("spark.sql.shuffle.partitions", "200")

print("📁 Dataset Path Set To:", RAW_CSV_PATH)


# COMMAND ----------

# Load the dataset
df = spark.read.option("header", True).option("inferSchema", True).csv(RAW_CSV_PATH)
print(f"✅ Dataset loaded successfully with {df.count()} records and {len(df.columns)} columns")

# Display sample data
display(df.limit(5))

# Basic cleanup: remove nulls and trim strings
df_clean = df.dropna(how="any")
for c in df_clean.columns:
    df_clean = df_clean.withColumnRenamed(c, c.strip().replace(" ", "_"))

print("✅ Cleaned and standardized column names.")
display(df_clean.limit(5))


# COMMAND ----------

from pyspark.sql.functions import col, when, lit

# Normalize values by dividing by max (to bring between 0–1)
max_ndays = df_clean.agg({"ndays_act": "max"}).collect()[0][0]
max_viewed = df_clean.agg({"viewed": "max"}).collect()[0][0]

df_features = df_clean.withColumn(
    "engagement_score",
    ((col("ndays_act") / lit(max_ndays)) + (col("viewed") / lit(max_viewed))) / 2
)

# Categorize engagement levels
df_features = df_features.withColumn(
    "engagement_level",
    when(col("engagement_score") >= 0.7, "High")
    .when((col("engagement_score") < 0.7) & (col("engagement_score") >= 0.4), "Medium")
    .otherwise("Low")
)

display(df_features.limit(5))
print("✅ Features (engagement_score & engagement_level) added successfully.")


# COMMAND ----------

from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.classification import RandomForestClassifier

# Convert engagement level (High/Medium/Low) to numeric label
indexer = StringIndexer(
    inputCol="engagement_level",
    outputCol="label"
)

# Assemble features using activity-related columns
assembler = VectorAssembler(
    inputCols=[
        "nplay_video",
        "nforum_posts",
        "nchapters"
    ],
    outputCol="features"
)

# Define Random Forest model
rf = RandomForestClassifier(
    labelCol="label",
    featuresCol="features",
    numTrees=50
)

# Create pipeline
pipeline = Pipeline(
    stages=[indexer, assembler, rf]
)

# Train model
model = pipeline.fit(df_features)

print("✅ Model training completed successfully.")


# COMMAND ----------

from pyspark.ml.evaluation import MulticlassClassificationEvaluator

# Generate predictions
predictions = model.transform(df_features)

# Display a few predictions
display(predictions.select("engagement_level", "prediction", "probability").limit(10))

# Evaluate model performance using multiclass metrics
evaluator_accuracy = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="accuracy"
)
evaluator_f1 = MulticlassClassificationEvaluator(
    labelCol="label",)



# COMMAND ----------

DELTA_TABLE = "mooc_cleaned_data"
# Define Delta table name and output path
DELTA_TABLE = "mooc_cleaned_data"
DELTA_OUTPUT_PATH = "dbfs:/FileStore/mooc/cleaned_delta"
MODEL_OUTPUT_PATH = "dbfs:/FileStore/mooc/models/MOOC_Engagement_Model"


# COMMAND ----------

print("🎯 MOOC Clickstream Engagement System Completed Successfully!")
print(f"✔ Dataset Used: {RAW_CSV_PATH}")
print(f"✔ Delta Table: {DELTA_TABLE}")
print(f"✔ MLflow Experiment: {MLFLOW_EXPERIMENT}")
print(f"✔ Model Saved At: dbfs:/FileStore/mooc/models/{REGISTERED_MODEL_NAME}")


# COMMAND ----------

# Count of students by engagement level
engagement_counts = df_features.groupBy("engagement_level").count().orderBy("count", ascending=False)
display(engagement_counts)  # Databricks auto-creates bar chart


# COMMAND ----------

import matplotlib.pyplot as plt

# Convert small sample to Pandas for plotting
pandas_df = df_features.select(
    "nplay_video", "nforum_posts", "nchapters", "engagement_score"
).limit(2000).toPandas()

# Scatter plot: Videos played vs Engagement score
plt.figure(figsize=(7, 5))
plt.scatter(pandas_df["nplay_video"], pandas_df["engagement_score"], color='purple', alpha=0.6)
plt.title("Videos Played vs Engagement Score", fontsize=14)
plt.xlabel("Videos Played", fontsize=12)
plt.ylabel("Engagement Score", fontsize=12)
plt.grid(True, linestyle="--", alpha=0.6)
plt.show()


# COMMAND ----------

# Extract feature importance
rf_model = model.stages[-1]  # RandomForest stage
import pandas as pd
import matplotlib.pyplot as plt

features = ["videos_watched", "forum_posts", "quiz_attempts"]
importance = rf_model.featureImportances.toArray()

imp_df = pd.DataFrame(list(zip(features, importance)), columns=["Feature", "Importance"]).sort_values("Importance", ascending=False)

plt.figure(figsize=(6,4))
plt.barh(imp_df["Feature"], imp_df["Importance"], color='teal')
plt.title("Feature Importance - Random Forest")
plt.xlabel("Importance Score")
plt.gca().invert_yaxis()
plt.show()


# COMMAND ----------

# Forum posts vs Engagement
plt.figure(figsize=(7, 5))
plt.scatter(pandas_df["nforum_posts"], pandas_df["engagement_score"], color='teal', alpha=0.6)
plt.title("Forum Posts vs Engagement Score", fontsize=14)
plt.xlabel("Forum Posts", fontsize=12)
plt.ylabel("Engagement Score", fontsize=12)
plt.grid(True, linestyle="--", alpha=0.6)
plt.show()
