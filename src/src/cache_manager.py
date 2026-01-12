import redis
import json
import os
from typing import Any, Optional
import logging

logger = logging.getLogger(__name__)


class CacheManager:
    def __init__(self, host: str = None, port: int = None):
        if host is None:
            host = os.getenv('REDIS_HOST', 'localhost')
        if port is None:
            port = int(os.getenv('REDIS_PORT', '6379'))

        try:
            self.redis_client = redis.Redis(
                host=host,
                port=port,
                decode_responses=True,
                socket_connect_timeout=5
            )
            self.redis_client.ping()
            logger.info(f"✅ Connesso a Redis: {host}:{port}")
            self.available = True
        except Exception as e:
            logger.warning(f"⚠️ Redis non disponibile: {e}")
            self.redis_client = None
            self.available = False

    def get(self, key: str) -> Optional[Any]:
        if not self.available:
            return None

        try:
            data = self.redis_client.get(key)
            if data:
                return json.loads(data)
        except Exception as e:
            logger.error(f"Errore get cache {key}: {e}")
        return None

    def set(self, key: str, value: Any, expire: int = 3600):
        if not self.available:
            return False

        try:
            self.redis_client.setex(
                key,
                expire,
                json.dumps(value)
            )
            return True
        except Exception as e:
            logger.error(f"Errore set cache {key}: {e}")
            return False

    def exists(self, key: str) -> bool:
        if not self.available:
            return False
        try:
            return bool(self.redis_client.exists(key))
        except:
            return False

    def delete(self, key: str):
        if not self.available:
            return False
        try:
            return self.redis_client.delete(key)
        except:
            return False

    def clear_all(self):
        if not self.available:
            return False
        try:
            self.redis_client.flushdb()
            logger.info("🗑️ Cache Redis pulita")
            return True
        except Exception as e:
            logger.error(f"Errore clear cache: {e}")
            return False


if __name__ == "__main__":
    cache = CacheManager()

    if cache.available:
        cache.set("test_key", {"data": "test_value"})
        result = cache.get("test_key")
        print(f"✅ Cache test: {result}")
    else:
        print("⚠️ Redis non disponibile")