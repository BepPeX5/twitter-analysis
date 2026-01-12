from pyspark.sql import DataFrame
from pyspark.sql.functions import col, desc, avg
import logging

logger = logging.getLogger(__name__)


def top_retweeted_tweets(df: DataFrame, top_n: int = 10) -> DataFrame:
    top_rt = df.select(
        "tweet_id", "screen_name", "text", "retweet_count", "favorite_count", "created_at"
    ).orderBy(desc("retweet_count")).limit(top_n)

    return top_rt


def top_liked_tweets(df: DataFrame, top_n: int = 10) -> DataFrame:
    top_fav = df.select(
        "tweet_id", "screen_name", "text", "retweet_count", "favorite_count", "created_at"
    ).orderBy(desc("favorite_count")).limit(top_n)

    return top_fav


def engagement_statistics(df: DataFrame) -> dict:
    stats = df.select(
        avg("retweet_count").alias("avg_retweets"),
        avg("favorite_count").alias("avg_favorites"),
        avg("hashtag_count").alias("avg_hashtags")
    ).collect()[0]

    return {
        'avg_retweets': float(stats['avg_retweets']),
        'avg_favorites': float(stats['avg_favorites']),
        'avg_hashtags': float(stats['avg_hashtags'])
    }


class EngagementAnalysis:
    def __init__(self, df: DataFrame, top_n: int = 10):
        self.df = df
        self.top_n = top_n

    def analyze_all(self) -> dict:
        logger.info("💬 Analisi engagement in corso...")

        results = {
            'top_retweeted': top_retweeted_tweets(self.df, self.top_n).toPandas().to_dict('records'),
            'top_liked': top_liked_tweets(self.df, self.top_n).toPandas().to_dict('records'),
            'statistics': engagement_statistics(self.df)
        }

        logger.info(f"✅ Analisi engagement completata - Top {self.top_n} tweet identificati")

        return results


if __name__ == "__main__":
    from src.spark_session import create_spark_session, stop_spark_session
    from src.data_loader import load_and_prepare_data

    spark = create_spark_session("Engagement-Analysis-Test")
    df = load_and_prepare_data(spark, sample=True)

    analyzer = EngagementAnalysis(df, top_n=5)
    results = analyzer.analyze_all()

    print("\n💬 Top 5 tweet più ritwittati:")
    for i, tweet in enumerate(results['top_retweeted'][:5], 1):
        print(f"   {i}. @{tweet['screen_name']}: {tweet['retweet_count']:,} RT")

    print(f"\n📊 Statistiche medie:")
    print(f"   Retweet: {results['statistics']['avg_retweets']:.2f}")
    print(f"   Likes: {results['statistics']['avg_favorites']:.2f}")

    stop_spark_session(spark)