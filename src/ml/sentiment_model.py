from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import col, length, regexp_replace, lower
from pyspark.ml import Pipeline
from pyspark.ml.feature import Tokenizer, StopWordsRemover, HashingTF, IDF
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from src.config import ML_CONFIG, STOPWORDS_EN
import logging

logger = logging.getLogger(__name__)


def prepare_text_for_ml(df: DataFrame) -> DataFrame:
    df_ml = df.select("tweet_id", "text", "created_at")

    df_ml = df_ml.withColumn(
        "clean_text",
        regexp_replace(lower(col("text")), r'http\S+|www\S+|@\w+|#\w+|[^a-z\s]', ' ')
    )

    df_ml = df_ml.filter(length(col("clean_text")) > 10)

    return df_ml


def create_sentiment_labels(df: DataFrame) -> DataFrame:
    positive_keywords = ['love', 'great', 'good', 'best', 'amazing', 'excellent', 'wonderful', 'fantastic', 'awesome',
                         'perfect']
    negative_keywords = ['hate', 'bad', 'worst', 'terrible', 'awful', 'horrible', 'disgusting', 'pathetic', 'useless',
                         'sucks']

    positive_pattern = '|'.join(positive_keywords)
    negative_pattern = '|'.join(negative_keywords)

    df_labeled = df.withColumn(
        "sentiment",
        col("clean_text").rlike(positive_pattern).cast("int")
    ).withColumn(
        "has_negative",
        col("clean_text").rlike(negative_pattern).cast("int")
    )

    df_labeled = df_labeled.filter(
        (col("sentiment") == 1) | (col("has_negative") == 1)
    ).withColumn(
        "label",
        (col("sentiment") == 1).cast("double")
    ).drop("sentiment", "has_negative")

    return df_labeled


def build_ml_pipeline() -> Pipeline:
    tokenizer = Tokenizer(inputCol="clean_text", outputCol="words")

    remover = StopWordsRemover(
        inputCol="words",
        outputCol="filtered_words",
        stopWords=STOPWORDS_EN
    )

    hashingTF = HashingTF(
        inputCol="filtered_words",
        outputCol="raw_features",
        numFeatures=ML_CONFIG['max_features']
    )

    idf = IDF(inputCol="raw_features", outputCol="features")

    lr = LogisticRegression(
        featuresCol="features",
        labelCol="label",
        maxIter=ML_CONFIG['max_iter'],
        regParam=ML_CONFIG['reg_param']
    )

    pipeline = Pipeline(stages=[tokenizer, remover, hashingTF, idf, lr])

    return pipeline


def train_sentiment_model(df: DataFrame):
    logger.info("🤖 Training sentiment model...")

    df_ml = prepare_text_for_ml(df)
    logger.info(f"   Testi preparati: {df_ml.count():,}")

    df_labeled = create_sentiment_labels(df_ml)
    logger.info(f"   Dati etichettati: {df_labeled.count():,}")

    positive_count = df_labeled.filter(col("label") == 1.0).count()
    negative_count = df_labeled.filter(col("label") == 0.0).count()
    logger.info(f"   Positivi: {positive_count:,}, Negativi: {negative_count:,}")

    train_data, test_data = df_labeled.randomSplit(
        [ML_CONFIG['train_test_split'], 1 - ML_CONFIG['train_test_split']],
        seed=ML_CONFIG['random_seed']
    )

    logger.info(f"   Train: {train_data.count():,}, Test: {test_data.count():,}")

    pipeline = build_ml_pipeline()
    model = pipeline.fit(train_data)

    logger.info("✅ Modello trainato!")

    predictions = model.transform(test_data)

    evaluator = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC")
    auc = evaluator.evaluate(predictions)

    logger.info(f"📊 AUC-ROC: {auc:.4f}")

    return model, auc


if __name__ == "__main__":
    from src.spark_session import create_spark_session, stop_spark_session
    from src.data_loader import load_and_prepare_data

    spark = create_spark_session("Sentiment-Model-Test")
    df = load_and_prepare_data(spark, sample=True)

    model, auc = train_sentiment_model(df)

    print(f"\n🎯 Modello trainato con AUC: {auc:.4f}")

    stop_spark_session(spark)