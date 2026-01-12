from pyspark.sql import DataFrame
from pyspark.sql.functions import col, count, sum as spark_sum, avg, desc
import logging

logger = logging.getLogger(__name__)


def top_active_users(df: DataFrame, top_n: int = 20) -> DataFrame:
    top_users = df.groupBy("screen_name", "user_id_str").agg(
        count("*").alias("tweet_count"),
        spark_sum("retweet_count").alias("total_retweets"),
        spark_sum("favorite_count").alias("total_favorites"),
        avg("retweet_count").alias("avg_retweets"),
        avg("favorite_count").alias("avg_favorites")
    ).orderBy(desc("tweet_count")).limit(top_n)

    return top_users


def user_engagement_stats(df: DataFrame) -> DataFrame:
    user_stats = df.groupBy("screen_name").agg(
        count("*").alias("tweets"),
        spark_sum("retweet_count").alias("total_retweets"),
        spark_sum("favorite_count").alias("total_favorites"),
        avg("hashtag_count").alias("avg_hashtags")
    )

    return user_stats


def users_by_tweet_count_distribution(df: DataFrame) -> DataFrame:
    distribution = df.groupBy("screen_name").agg(
        count("*").alias("tweet_count")
    ).groupBy("tweet_count").agg(
        count("*").alias("user_count")
    ).orderBy("tweet_count")

    return distribution


class UserAnalysis:
    def __init__(self, df: DataFrame, top_n: int = 20):
        self.df = df
        self.top_n = top_n

    def analyze_all(self) -> dict:
        logger.info("👥 Analisi utenti in corso...")

        results = {
            'top_users': top_active_users(self.df, self.top_n).toPandas().to_dict('records'),
            'distribution': users_by_tweet_count_distribution(self.df).limit(50).toPandas().to_dict('records')
        }

        logger.info(f"✅ Analisi utenti completata - Top {self.top_n} utenti identificati")

        return results


if __name__ == "__main__":
    from src.spark_session import create_spark_session, stop_spark_session
    from src.data_loader import load_and_prepare_data

    spark = create_spark_session("User-Analysis-Test")
    df = load_and_prepare_data(spark, sample=True)

    analyzer = UserAnalysis(df, top_n=10)
    results = analyzer.analyze_all()

    print("\n👥 Top 10 utenti più attivi:")
    for i, user in enumerate(results['top_users'][:10], 1):
        print(f"   {i}. @{user['screen_name']}: {user['tweet_count']} tweets")

    stop_spark_session(spark)