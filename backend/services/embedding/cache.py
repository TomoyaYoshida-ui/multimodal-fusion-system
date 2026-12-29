"""
Embedding Cache - 向量缓存服务
使用 diskcache 实现持久化缓存，避免重复计算
"""

import hashlib
from functools import wraps
from pathlib import Path
from typing import Any, Callable, List, Optional, cast

from config.settings import settings


class EmbeddingCache:
    """
    Embedding 缓存管理器

    使用 diskcache 实现磁盘持久化缓存，支持:
    - 自动过期
    - 缓存统计
    - 手动清理
    """

    def __init__(self, cache_dir: str = None, ttl: int = None, model_name: str = None):
        """
        初始化缓存管理器

        Args:
            cache_dir: 缓存目录
            ttl: 缓存过期时间（秒）
            model_name: 模型名称（用于生成缓存键）
        """
        self.cache_dir = cache_dir or settings.CACHE_DIR
        self.ttl = ttl or settings.CACHE_TTL
        self.model_name = model_name or settings.EMBEDDING_MODEL

        self._cache = None
        self._init_cache()

    def _init_cache(self) -> None:
        """初始化 diskcache"""
        try:
            import diskcache

            cache_path = Path(self.cache_dir) / "embeddings"
            cache_path.mkdir(parents=True, exist_ok=True)
            self._cache = diskcache.Cache(
                str(cache_path), size_limit=1024 * 1024 * 1024  # 1GB 限制
            )
        except ImportError:
            self._cache = None

    def _get_cache_key(self, text: str) -> str:
        """
        生成缓存键

        使用模型名称和文本内容的 SHA256 哈希作为键
        """
        content = f"{self.model_name}:{text}"
        return hashlib.sha256(content.encode()).hexdigest()

    def get(self, text: str) -> Optional[List[float]]:
        """
        从缓存获取向量

        Args:
            text: 输入文本

        Returns:
            缓存的向量，如果不存在则返回 None
        """
        if self._cache is None:
            return None

        key = self._get_cache_key(text)
        return self._cache.get(key)

    def set(self, text: str, embedding: List[float]) -> None:
        """
        将向量存入缓存

        Args:
            text: 输入文本
            embedding: 向量
        """
        if self._cache is None:
            return

        key = self._get_cache_key(text)
        self._cache.set(key, embedding, expire=self.ttl)

    def get_batch(self, texts: List[str]) -> dict:
        """
        批量从缓存获取向量

        Args:
            texts: 输入文本列表

        Returns:
            字典，键为文本索引，值为缓存的向量
        """
        if self._cache is None:
            return {}

        result = {}
        for i, text in enumerate(texts):
            cached = self.get(text)
            if cached is not None:
                result[i] = cached
        return result

    def set_batch(self, texts: List[str], embeddings: List[List[float]]) -> None:
        """
        批量将向量存入缓存

        Args:
            texts: 输入文本列表
            embeddings: 向量列表
        """
        if self._cache is None:
            return

        for text, embedding in zip(texts, embeddings):
            self.set(text, embedding)

    def delete(self, text: str) -> bool:
        """
        从缓存删除向量

        Args:
            text: 输入文本

        Returns:
            是否删除成功
        """
        if self._cache is None:
            return False

        key = self._get_cache_key(text)
        return self._cache.delete(key)

    def clear(self) -> None:
        """清空所有缓存"""
        if self._cache is not None:
            self._cache.clear()

    def stats(self) -> dict:
        """
        获取缓存统计信息

        Returns:
            包含缓存大小、命中率等信息的字典
        """
        if self._cache is None:
            return {"enabled": False}

        return {
            "enabled": True,
            "size": len(self._cache),
            "volume": self._cache.volume(),
            "directory": str(self._cache.directory),
        }

    def close(self) -> None:
        """关闭缓存"""
        if self._cache is not None:
            self._cache.close()


def cached_embedding(cache: EmbeddingCache = None):
    """
    缓存装饰器

    用于装饰 embed_text 方法，自动处理缓存逻辑

    Args:
        cache: EmbeddingCache 实例，如果为 None 则创建新实例

    Usage:
        @cached_embedding()
        def embed_text(self, text: str) -> List[float]:
            # 实际的向量化逻辑
            pass
    """
    _cache = cache or EmbeddingCache()

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(self, text: str, *args, **kwargs) -> List[float]:
            # 尝试从缓存获取
            cached = _cache.get(text)
            if cached is not None:
                return cached

            # 调用原始函数
            result = func(self, text, *args, **kwargs)

            # 存入缓存
            _cache.set(text, result)

            return result

        # 添加缓存管理方法
        w = cast(Any, wrapper)
        w.cache = _cache
        w.clear_cache = _cache.clear
        w.cache_stats = _cache.stats

        return wrapper

    return decorator


def cached_batch_embedding(cache: EmbeddingCache = None):
    """
    批量缓存装饰器

    用于装饰 embed_batch 方法，自动处理批量缓存逻辑

    Args:
        cache: EmbeddingCache 实例

    Usage:
        @cached_batch_embedding()
        def embed_batch(self, texts: List[str]) -> List[List[float]]:
            # 实际的批量向量化逻辑
            pass
    """
    _cache = cache or EmbeddingCache()

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(self, texts: List[str], *args, **kwargs) -> List[List[float]]:
            if not texts:
                return []

            # 检查缓存
            cached_results = _cache.get_batch(texts)

            # 找出未缓存的文本
            uncached_indices = [i for i in range(len(texts)) if i not in cached_results]
            uncached_texts = [texts[i] for i in uncached_indices]

            # 如果所有都已缓存，直接返回
            if not uncached_texts:
                return [cached_results[i] for i in range(len(texts))]

            # 调用原始函数处理未缓存的文本
            new_embeddings = func(self, uncached_texts, *args, **kwargs)

            # 存入缓存
            _cache.set_batch(uncached_texts, new_embeddings)

            # 合并结果
            for idx, embedding in zip(uncached_indices, new_embeddings):
                cached_results[idx] = embedding

            return [cached_results[i] for i in range(len(texts))]

        w = cast(Any, wrapper)
        w.cache = _cache
        w.clear_cache = _cache.clear
        w.cache_stats = _cache.stats

        return wrapper

    return decorator


# 全局缓存实例
_embedding_cache: Optional[EmbeddingCache] = None


def get_embedding_cache() -> EmbeddingCache:
    """获取全局缓存实例"""
    global _embedding_cache
    if _embedding_cache is None:
        _embedding_cache = EmbeddingCache()
    return _embedding_cache
