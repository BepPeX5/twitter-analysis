from pyspark.sql import DataFrame
from pyspark.sql.functions import col, explode, split, lower, trim, count, desc
import logging

logger = logging.getLogger(__name__)


def extract_hashtags(df: DataFrame) -> DataFrame:
    df_with_hashtags = df.filter(col("hashtags").isNotNull())

    hashtags_exploded = df_with_hashtags.select(
        explode(split(col("hashtags"), ",")).alias("hashtag")
    ).withColumn("hashtag", lower(trim(col("hashtag"))))

    return hashtags_exploded


def top_hashtags(df: DataFrame, top_n: int = 30) -> DataFrame:
    hashtags_df = extract_hashtags(df)

    top_tags = hashtags_df.groupBy("hashtag").agg(
        count("*").alias("count")
    ).filter(col("hashtag") != "").orderBy(desc("count")).limit(top_n)

    return top_tags


def hashtag_cooccurrence(df: DataFrame, top_n: int = 20) -> DataFrame:
    df_hashtags = df.filter(col("hashtags").isNotNull())

    hashtag_pairs = df_hashtags.select(
        explode(split(col("hashtags"), ",")).alias("tag1"),
        col("hashtags")
    ).select(
        trim(lower(col("tag1"))).alias("tag1"),
        explode(split(col("hashtags"), ",")).alias("tag2")
    ).withColumn("tag2", trim(lower(col("tag2"))))

    cooccurrence = hashtag_pairs.filter(
        (col("tag1") != col("tag2")) &
        (col("tag1") != "") &
        (col("tag2") != "")
    ).groupBy("tag1", "tag2").agg(
        count("*").alias("cooccurrence_count")
    ).orderBy(desc("cooccurrence_count")).limit(top_n)

    return cooccurrence


class HashtagAnalysis:
    def __init__(self, df: DataFrame, top_n: int = 30):
        self.df = df
        self.top_n = top_n

    def analyze_all(self) -> dict:
        logger.info("🏷️ Analisi hashtag in corso...")

        results = {
            'top_hashtags': top_hashtags(self.df, self.top_n).toPandas().to_dict('records'),
            'cooccurrence': hashtag_cooccurrence(self.df, 20).toPandas().to_dict('records')
        }

        logger.info(f"✅ Analisi hashtag completata - Top {self.top_n} hashtag identificati")

        return results


if __name__ == "__main__":
    from src.spark_session import create_spark_session, stop_spark_session
    from src.data_loader import load_and_prepare_data

    spark = create_spark_session("Hashtag-Analysis-Test")
    df = load_and_prepare_data(spark, sample=True)

    analyzer = HashtagAnalysis(df, top_n=20)
    results = analyzer.analyze_all()

    print("\n🏷️ Top 20 hashtag:")
    for i, tag in enumerate(results['top_hashtags'][:20], 1):
        print(f"   {i}. #{tag['hashtag']}: {tag['count']:,} occorrenze")

    stop_spark_session(spark)