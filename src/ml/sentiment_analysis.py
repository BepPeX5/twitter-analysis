from pyspark.sql import DataFrame
from pyspark.sql.functions import col, dayofmonth, count, avg, when
import logging

logger = logging.getLogger(__name__)


def predict_sentiment(df: DataFrame, model):
    logger.info("🔮 Predizione sentiment su dataset...")

    from src.ml.sentiment_model import prepare_text_for_ml
    df_ml = prepare_text_for_ml(df)

    predictions = model.transform(df_ml)

    predictions = predictions.withColumn(
        "sentiment_label",
        when(col("prediction") == 1.0, "positive").otherwise("negative")
    )

    logger.info(f"✅ Sentiment predetto per {predictions.count():,} tweet")

    return predictions


def sentiment_over_time(predictions: DataFrame) -> DataFrame:
    sentiment_time = predictions.groupBy(
        dayofmonth(col("created_at")).alias("day"),
        col("sentiment_label")
    ).agg(
        count("*").alias("count")
    ).orderBy("day", "sentiment_label")

    return sentiment_time


def sentiment_statistics(predictions: DataFrame) -> dict:
    total = predictions.count()
    positive = predictions.filter(col("sentiment_label") == "positive").count()
    negative = predictions.filter(col("sentiment_label") == "negative").count()

    return {
        'total': total,
        'positive': positive,
        'negative': negative,
        'positive_pct': (positive / total * 100) if total > 0 else 0,
        'negative_pct': (negative / total * 100) if total > 0 else 0
    }


class SentimentAnalysis:
    def __init__(self, df: DataFrame, model):
        self.df = df
        self.model = model

    def analyze_all(self) -> dict:
        logger.info("😊 Analisi sentiment in corso...")

        predictions = predict_sentiment(self.df, self.model)

        results = {
            'sentiment_over_time': sentiment_over_time(predictions).toPandas().to_dict('records'),
            'statistics': sentiment_statistics(predictions)
        }

        logger.info("✅ Analisi sentiment completata")

        return results


if __name__ == "__main__":
    from src.spark_session import create_spark_session, stop_spark_session
    from src.data_loader import load_and_prepare_data
    from src.ml.sentiment_model import train_sentiment_model

    spark = create_spark_session("Sentiment-Analysis-Test")
    df = load_and_prepare_data(spark, sample=True)

    model, auc = train_sentiment_model(df)

    analyzer = SentimentAnalysis(df, model)
    results = analyzer.analyze_all()

    print(f"\n😊 Statistiche sentiment:")
    print(f"   Positivi: {results['statistics']['positive']:,} ({results['statistics']['positive_pct']:.1f}%)")
    print(f"   Negativi: {results['statistics']['negative']:,} ({results['statistics']['negative_pct']:.1f}%)")

    stop_spark_session(spark)