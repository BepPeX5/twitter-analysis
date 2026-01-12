from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import col, to_timestamp, trim, lower, split, size, when
from pyspark.sql.types import StructType, StructField, StringType, LongType, BooleanType, DoubleType
from src.config import get_data_path, TWITTER_SCHEMA_COLUMNS, SAMPLING_CONFIG, IN_DOCKER
import logging

logger = logging.getLogger(__name__)


def define_schema() -> StructType:
    return StructType([
        StructField("tweet_id", StringType(), True),
        StructField("created_at", StringType(), True),
        StructField("user_id_str", StringType(), True),
        StructField("screen_name", StringType(), True),
        StructField("text", StringType(), True),
        StructField("hashtags", StringType(), True),
        StructField("retweet_count", LongType(), True),
        StructField("favorite_count", LongType(), True),
        StructField("in_reply_to_screen_name", StringType(), True),
        StructField("source", StringType(), True),
        StructField("retweeted", BooleanType(), True),
        StructField("lang", StringType(), True),
        StructField("location", StringType(), True),
        StructField("place_name", StringType(), True),
        StructField("place_lat", DoubleType(), True),
        StructField("place_lon", DoubleType(), True),
    ])


def load_tweets_data(spark: SparkSession, sample: bool = None) -> DataFrame:
    if sample is None:
        sample = SAMPLING_CONFIG['enabled']

    logger.info("📂 Caricamento dataset Twitter...")

    if IN_DOCKER:
        data_path = "/opt/spark-data/*.csv"
    else:
        data_path = str(get_data_path("*.csv"))

    logger.info(f"   Path: {data_path}")

    schema = define_schema()

    df = spark.read \
        .option("header", "true") \
        .option("multiLine", "true") \
        .option("escape", '"') \
        .schema(schema) \
        .csv(data_path)

    if sample:
        logger.info(f"   Sampling: {SAMPLING_CONFIG['fraction'] * 100}%")
        logger.info(" sono  ui pisellone")
        df = df.sample(
            withReplacement=False,
            fraction=SAMPLING_CONFIG['fraction'],
            seed=SAMPLING_CONFIG['seed']
        )

    total_rows = df.count()
    logger.info(f"✅ Dataset caricato: {total_rows:,} tweet")

    return df


def clean_tweets_data(df: DataFrame) -> DataFrame:
    logger.info("🧹 Pulizia dati...")

    initial_count = df.count()

    df_clean = df.filter(col("tweet_id").isNotNull())
    df_clean = df_clean.filter(col("text").isNotNull())
    df_clean = df_clean.filter(col("created_at").isNotNull())

    df_clean = df_clean.withColumn(
        "created_at",
        to_timestamp(col("created_at"), "yyyy-MM-dd HH:mm:ss")
    )

    df_clean = df_clean.withColumn("text", trim(col("text")))
    df_clean = df_clean.withColumn("screen_name", trim(col("screen_name")))
    df_clean = df_clean.withColumn("lang", lower(trim(col("lang"))))

    df_clean = df_clean.withColumn(
        "hashtag_count",
        when(col("hashtags").isNull(), 0)
        .otherwise(size(split(col("hashtags"), ",")))
    )

    df_clean = df_clean.fillna({
        "retweet_count": 0,
        "favorite_count": 0,
        "location": "Unknown",
        "retweeted": False
    })

    final_count = df_clean.count()
    removed = initial_count - final_count

    logger.info(f"✅ Pulizia completata:")
    logger.info(f"   Righe iniziali: {initial_count:,}")
    logger.info(f"   Righe rimosse: {removed:,}")
    logger.info(f"   Righe finali: {final_count:,}")

    return df_clean


def load_and_prepare_data(spark: SparkSession, sample: bool = None) -> DataFrame:
    df_raw = load_tweets_data(spark, sample)
    df_clean = clean_tweets_data(df_raw)

    df_clean.cache()
    logger.info("💾 Dataset cached in memoria Spark")

    return df_clean


if __name__ == "__main__":
    from src.spark_session import create_spark_session, stop_spark_session

    spark = create_spark_session("Test-DataLoader")

    df = load_and_prepare_data(spark, sample=True)

    print("\n📊 Schema:")
    df.printSchema()

    print("\n🔍 Sample data:")
    df.select("tweet_id", "screen_name", "text", "lang").show(5, truncate=50)

    print(f"\n📈 Statistiche:")
    print(f"   Totale tweet: {df.count():,}")
    print(f"   Partizioni: {df.rdd.getNumPartitions()}")

    stop_spark_session(spark)