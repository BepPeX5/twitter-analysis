from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import col, date_format, hour, dayofmonth, count, sum as spark_sum
from src.cache_manager import CacheManager
import logging

logger = logging.getLogger(__name__)


def tweets_by_day(df: DataFrame) -> DataFrame:
    daily_tweets = df.groupBy(
        dayofmonth(col("created_at")).alias("day")
    ).agg(
        count("*").alias("tweet_count")
    ).orderBy("day")

    return daily_tweets


def tweets_by_hour(df: DataFrame) -> DataFrame:
    hourly_tweets = df.groupBy(
        hour(col("created_at")).alias("hour")
    ).agg(
        count("*").alias("tweet_count")
    ).orderBy("hour")

    return hourly_tweets


def engagement_by_day(df: DataFrame) -> DataFrame:
    daily_engagement = df.groupBy(
        dayofmonth(col("created_at")).alias("day")
    ).agg(
        spark_sum("retweet_count").alias("total_retweets"),
        spark_sum("favorite_count").alias("total_favorites"),
        count("*").alias("tweet_count")
    ).orderBy("day")

    return daily_engagement


def tweets_by_language_over_time(df: DataFrame) -> DataFrame:
    lang_time = df.groupBy(
        dayofmonth(col("created_at")).alias("day"),
        col("lang")
    ).agg(
        count("*").alias("tweet_count")
    ).orderBy("day", col("tweet_count").desc())

    return lang_time


class TemporalAnalysis:
    def __init__(self, df: DataFrame, cache: CacheManager = None):
        self.df = df
        self.cache = cache

    def analyze_all(self) -> dict:
        logger.info("📅 Analisi temporale in corso...")

        results = {}

        cache_key_daily = "temporal_tweets_by_day"
        if self.cache and self.cache.exists(cache_key_daily):
            logger.info("   Cache hit: tweets by day")
            results['tweets_by_day'] = self.cache.get(cache_key_daily)
        else:
            results['tweets_by_day'] = tweets_by_day(self.df).toPandas().to_dict('records')
            if self.cache:
                self.cache.set(cache_key_daily, results['tweets_by_day'])

        results['tweets_by_hour'] = tweets_by_hour(self.df).toPandas().to_dict('records')
        results['engagement_by_day'] = engagement_by_day(self.df).toPandas().to_dict('records')
        results['lang_over_time'] = tweets_by_language_over_time(self.df).limit(100).toPandas().to_dict('records')

        logger.info("✅ Analisi temporale completata")

        return results


if __name__ == "__main__":
    from src.spark_session import create_spark_session, stop_spark_session
    from src.data_loader import load_and_prepare_data

    spark = create_spark_session("Temporal-Analysis-Test")
    df = load_and_prepare_data(spark, sample=True)

    analyzer = TemporalAnalysis(df)
    results = analyzer.analyze_all()

    print("\n📊 Tweet per giorno:")
    for r in results['tweets_by_day'][:5]:
        print(f"   Giorno {r['day']}: {r['tweet_count']:,} tweets")

    stop_spark_session(spark)