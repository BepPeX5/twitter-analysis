import os
from pathlib import Path

# ============================================================================
# RILEVAMENTO AMBIENTE
# ============================================================================

# Rileva se siamo in container Docker o locale
IN_DOCKER = os.path.exists('/.dockerenv')
ENVIRONMENT = os.getenv('ENVIRONMENT', 'local')  # local, docker, production

print(f"🔍 Ambiente rilevato: {'DOCKER' if IN_DOCKER else 'LOCAL'}")

# ============================================================================
# PATH E DIRECTORY
# ============================================================================

if IN_DOCKER:
    # Path dentro container Docker
    BASE_DIR = Path('/opt')
    DATA_DIR = BASE_DIR / 'spark-data'
    RESULTS_DIR = BASE_DIR / 'spark-results'
    LOGS_DIR = BASE_DIR / 'spark-logs'
else:
    # Path locale Windows
    BASE_DIR = Path(__file__).parent.parent
    DATA_DIR = BASE_DIR / 'data'
    RESULTS_DIR = BASE_DIR / 'results'
    LOGS_DIR = BASE_DIR / 'logs'

FIGURES_DIR = RESULTS_DIR / 'figures'
DATA_OUTPUT_DIR = RESULTS_DIR / 'data'

# Crea directory se non esistono (solo se locale)
if not IN_DOCKER:
    for directory in [DATA_DIR, RESULTS_DIR, FIGURES_DIR, DATA_OUTPUT_DIR, LOGS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

# ============================================================================
# CONFIGURAZIONE SPARK
# ============================================================================

# Configura variabili ambiente per PySpark
os.environ['PYSPARK_PYTHON'] = 'python3' if IN_DOCKER else 'python'
os.environ['PYSPARK_DRIVER_PYTHON'] = 'python3' if IN_DOCKER else 'python'

# URL Spark Master (cluster o locale)
SPARK_MASTER_URL = os.getenv('SPARK_MASTER_URL',
                              'spark://spark-master:7077' if IN_DOCKER else 'local[*]')

# URL Redis (cluster o locale)
REDIS_HOST = os.getenv('REDIS_HOST', 'redis' if IN_DOCKER else 'localhost')
REDIS_PORT = int(os.getenv('REDIS_PORT', '6379'))

# Configurazioni Spark
SPARK_CONFIG = {
    'app_name': 'Twitter-BigData-Analysis-Distributed',
    'master': SPARK_MASTER_URL,
    'configs': {
        'spark.driver.memory': '2g',
        'spark.executor.memory': '2g',
        'spark.executor.cores': '2',
        'spark.cores.max': '4' if IN_DOCKER else '8',
        'spark.sql.shuffle.partitions': '200',
        'spark.default.parallelism': '8',
        'spark.sql.adaptive.enabled': 'true',
        'spark.sql.adaptive.coalescePartitions.enabled': 'true',
        # Configurazioni per cluster distribuito
        'spark.driver.host': 'spark-master' if IN_DOCKER else 'localhost',
        'spark.driver.bindAddress': '0.0.0.0' if IN_DOCKER else 'localhost',
    }
}

# ============================================================================
# SCHEMA DATASET TWITTER
# ============================================================================

TWITTER_SCHEMA_COLUMNS = [
    'tweet_id', 'created_at', 'user_id_str', 'screen_name', 'text',
    'hashtags', 'retweet_count', 'favorite_count', 'in_reply_to_screen_name',
    'source', 'retweeted', 'lang', 'location', 'place_name', 'place_lat', 'place_lon'
]

# ============================================================================
# CONFIGURAZIONE ANALISI
# ============================================================================

ANALYSIS_PERIOD = {'month': 'October', 'year': 2024, 'days': 31}
PRIMARY_LANGUAGE = 'en'
TOP_N = {'users': 20, 'hashtags': 30, 'tweets': 10}
SAMPLING_CONFIG = {'enabled': False, 'fraction': 0.1, 'seed': 42}

# ============================================================================
# CONFIGURAZIONE MACHINE LEARNING
# ============================================================================

ML_CONFIG = {
    'train_test_split': 0.8,
    'random_seed': 42,
    'min_token_length': 3,
    'max_features': 10000,
    'model_type': 'logistic_regression',
    'max_iter': 100,
    'reg_param': 0.01,
    'sentiment_labels': {0: 'negative', 1: 'positive'}
}

STOPWORDS_EN = [
    'i', 'me', 'my', 'myself', 'we', 'our', 'you', 'your', 'he', 'him',
    'she', 'her', 'it', 'they', 'them', 'what', 'which', 'who', 'this',
    'that', 'am', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
    'have', 'has', 'had', 'do', 'does', 'did', 'a', 'an', 'the', 'and',
    'but', 'if', 'or', 'because', 'as', 'of', 'at', 'by', 'for', 'with',
    'about', 'into', 'through', 'during', 'to', 'from', 'in', 'out', 'on',
    'off', 'over', 'under', 'then', 'once', 'here', 'there', 'when', 'where',
    'all', 'both', 'each', 'more', 'most', 'other', 'some', 'no', 'not',
    'only', 'own', 'same', 'so', 'than', 'too', 'very', 'just', 'rt',
    'https', 'http', 'amp'
]

# ============================================================================
# VISUALIZZAZIONE
# ============================================================================

COLOR_PALETTE = {
    'primary': '#1DA1F2', 'secondary': '#14171A', 'accent': '#657786',
    'positive': '#2ecc71', 'negative': '#e74c3c', 'neutral': '#95a5a6'
}

PLOT_CONFIG = {
    'figure_size': (12, 6), 'dpi': 100,
    'style': 'seaborn-v0_8-darkgrid', 'font_size': 12, 'title_size': 16
}

# ============================================================================
# LOGGING
# ============================================================================

LOGGING_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'file': str(LOGS_DIR / 'twitter_analysis.log')
}

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def get_data_path(filename: str = None) -> Path:
    return DATA_DIR / filename if filename else DATA_DIR

def get_output_path(filename: str, subfolder: str = None) -> Path:
    if subfolder == 'figures':
        return FIGURES_DIR / filename
    elif subfolder == 'data':
        return DATA_OUTPUT_DIR / filename
    return RESULTS_DIR / filename

def print_config_summary():
    print("=" * 70)
    print("CONFIGURAZIONE TWITTER BIG DATA ANALYSIS - ARCHITETTURA DISTRIBUITA")
    print("=" * 70)
    print(f"\n🌍 Ambiente: {'DOCKER (Cluster Distribuito)' if IN_DOCKER else 'LOCAL'}")
    print(f"\n📂 Directory:")
    print(f"   Base: {BASE_DIR}")
    print(f"   Dati: {DATA_DIR}")
    print(f"   Risultati: {RESULTS_DIR}")
    print(f"   Log: {LOGS_DIR}")
    print(f"\n⚙️  Spark:")
    print(f"   Master URL: {SPARK_MASTER_URL}")
    print(f"   App: {SPARK_CONFIG['app_name']}")
    print(f"   Driver Memory: {SPARK_CONFIG['configs']['spark.driver.memory']}")
    print(f"   Executor Memory: {SPARK_CONFIG['configs']['spark.executor.memory']}")
    print(f"   Total Cores: {SPARK_CONFIG['configs']['spark.cores.max']}")
    print(f"\n💾 Redis Cache:")
    print(f"   Host: {REDIS_HOST}")
    print(f"   Port: {REDIS_PORT}")
    print(f"\n🤖 Machine Learning:")
    print(f"   Modello: {ML_CONFIG['model_type']}")
    print(f"   Train/Test Split: {ML_CONFIG['train_test_split']}")
    print("=" * 70)

if __name__ == "__main__":
    print_config_summary()
