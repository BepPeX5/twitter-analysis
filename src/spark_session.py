from pyspark.sql import SparkSession
from src.config import SPARK_CONFIG, IN_DOCKER, SPARK_MASTER_URL
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_spark_session(app_name: str = None) -> SparkSession:
    """
    Crea e configura una sessione Spark.

    In modalità Docker: si connette al cluster Spark (Master + Workers)
    In modalità locale: usa local[*] per simulare parallelismo

    Args:
        app_name: Nome dell'applicazione (opzionale)

    Returns:
        SparkSession configurata
    """
    if app_name is None:
        app_name = SPARK_CONFIG['app_name']

    logger.info(f"🚀 Creazione Spark Session: {app_name}")
    logger.info(f"📍 Ambiente: {'CLUSTER DISTRIBUITO (Docker)' if IN_DOCKER else 'LOCALE'}")
    logger.info(f"🔗 Master URL: {SPARK_MASTER_URL}")

    # Builder base
    builder = SparkSession.builder.appName(app_name)

    # Configura master
    builder = builder.master(SPARK_CONFIG['master'])

    # Applica configurazioni Spark
    for key, value in SPARK_CONFIG['configs'].items():
        builder = builder.config(key, value)

    # Crea sessione
    spark = builder.getOrCreate()

    # Imposta log level
    spark.sparkContext.setLogLevel("WARN")

    # Info sessione
    logger.info(f"✅ Spark Session creata!")
    logger.info(f"   Spark Version: {spark.version}")
    logger.info(f"   Master: {spark.sparkContext.master}")
    logger.info(f"   App ID: {spark.sparkContext.applicationId}")

    if IN_DOCKER:
        logger.info(f"   🌐 Web UI: http://spark-master:8080")
        logger.info(f"   👷 Workers attesi: 2")

    return spark


def stop_spark_session(spark: SparkSession):
    """
    Chiude correttamente la sessione Spark
    """
    if spark:
        logger.info("🛑 Chiusura Spark Session...")
        spark.stop()
        logger.info("✅ Spark Session chiusa correttamente")


def get_spark_info(spark: SparkSession) -> dict:
    """
    Restituisce informazioni sulla sessione Spark attiva
    """
    sc = spark.sparkContext

    info = {
        'app_name': sc.appName,
        'app_id': sc.applicationId,
        'master': sc.master,
        'spark_version': spark.version,
        'default_parallelism': sc.defaultParallelism,
        'python_version': sc.pythonVer,
    }

    return info


# Test del modulo
if __name__ == "__main__":
    print("=" * 70)
    print("TEST SPARK SESSION - ARCHITETTURA DISTRIBUITA")
    print("=" * 70)

    # Crea sessione
    spark = create_spark_session("Test-Distributed")

    # Mostra info
    info = get_spark_info(spark)
    print("\n📊 Informazioni Sessione:")
    for key, value in info.items():
        print(f"   {key}: {value}")

    # Test creazione DataFrame
    print("\n🧪 Test DataFrame:")
    test_data = [
        ("Alice", 28, "Data Scientist"),
        ("Bob", 35, "Engineer"),
        ("Charlie", 42, "Analyst")
    ]
    df = spark.createDataFrame(test_data, ["Name", "Age", "Job"])

    print(f"   Righe: {df.count()}")
    print(f"   Partizioni: {df.rdd.getNumPartitions()}")

    df.show()

    # Chiudi
    stop_spark_session(spark)

    print("\n✅ Test completato!")