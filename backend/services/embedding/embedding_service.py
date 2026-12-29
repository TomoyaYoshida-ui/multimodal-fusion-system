"""
Embedding Service - BGE-M3 语义向量化服务
实现文本到向量的转换，支持批量处理和缓存
"""

import hashlib
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Union, cast

import numpy as np

from config.settings import settings


class EmbeddingError(Exception):
    """Embedding 相关错误"""

    pass


class EmbeddingServiceInterface(ABC):
    """Embedding 服务接口"""

    @abstractmethod
    def embed_text(self, text: str) -> List[float]:
        """
        将单个文本转换为向量

        Args:
            text: 输入文本

        Returns:
            向量列表
        """
        pass

    @abstractmethod
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """
        批量将文本转换为向量

        Args:
            texts: 输入文本列表

        Returns:
            向量列表的列表
        """
        pass

    @abstractmethod
    def get_dimension(self) -> int:
        """获取向量维度"""
        pass


class EmbeddingService(EmbeddingServiceInterface):
    """
    BGE-M3 Embedding 服务实现

    支持两种模式:
    1. 本地模型加载 (使用 sentence-transformers 或 FlagEmbedding)
    2. API 调用模式 (通过配置的 API URL)
    """

    def __init__(
        self,
        model_name: str = None,
        dimension: int = None,
        api_url: str = None,
        use_cache: bool = True,
        cache_dir: str = None,
    ):
        """
        初始化 Embedding 服务

        Args:
            model_name: 模型名称，默认使用配置中的 EMBEDDING_MODEL
            dimension: 向量维度，默认使用配置中的 EMBEDDING_DIMENSION
            api_url: API URL，如果提供则使用 API 模式
            use_cache: 是否启用缓存
            cache_dir: 缓存目录
        """
        self.model_name = (
            model_name or settings.EMBEDDING_MODEL_PATH or settings.EMBEDDING_MODEL
        )
        self.dimension = dimension or settings.EMBEDDING_DIMENSION
        self.api_url: str | None = api_url or settings.EMBEDDING_API_URL
        self.use_cache = use_cache
        self.cache_dir = cache_dir or settings.CACHE_DIR

        self._model: Any | None = None
        self._model_type: str | None = None
        self._cache = None
        self._last_cache_hit: Optional[bool] = None

        # 初始化缓存
        if self.use_cache:
            self._init_cache()

    def _init_cache(self) -> None:
        """初始化磁盘缓存"""
        try:
            import diskcache

            cache_path = Path(self.cache_dir) / "embeddings"
            cache_path.mkdir(parents=True, exist_ok=True)
            self._cache = diskcache.Cache(str(cache_path))
        except ImportError:
            self._cache = None

    def _get_cache_key(self, text: str) -> str:
        """生成缓存键"""
        return hashlib.sha256(f"{self.model_name}:{text}".encode()).hexdigest()

    def _get_from_cache(self, text: str) -> Optional[List[float]]:
        """从缓存获取向量"""
        if self._cache is None:
            return None
        key = self._get_cache_key(text)
        return self._cache.get(key)

    def _set_to_cache(self, text: str, embedding: List[float]) -> None:
        """将向量存入缓存"""
        if self._cache is None:
            return
        key = self._get_cache_key(text)
        self._cache.set(key, embedding, expire=settings.CACHE_TTL)

    def _load_model(self) -> None:
        """加载本地模型"""
        if self._model is not None:
            return

        if settings.MODEL_OFFLINE:
            os.environ.setdefault("DISABLE_MODEL_SOURCE_CHECK", "True")
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
            model_path = Path(self.model_name)
            if not model_path.exists():
                print(
                    f"[WARNING] 离线模式未找到本地 Embedding 模型: {self.model_name}，使用哈希备选方案"
                )
                self._model_type = "hash_fallback"
                self._model = "hash"
                return

        try:
            # 尝试使用 FlagEmbedding (推荐用于 BGE 模型)
            from FlagEmbedding import FlagModel

            self._model = FlagModel(
                self.model_name,
                query_instruction_for_retrieval="为这个句子生成表示以用于检索相关文章：",
            )
            self._model_type = "flag"
        except (ImportError, Exception) as e:
            try:
                # 回退到 sentence-transformers
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.model_name)
                self._model_type = "sentence_transformers"
            except (ImportError, Exception) as e2:
                # 使用哈希备选方案（用于开发测试）
                print(f"[WARNING] 无法加载 Embedding 模型，使用哈希备选方案: {e2}")
                self._model_type = "hash_fallback"
                self._model = "hash"  # 标记使用哈希

    def _embed_with_local_model(self, texts: List[str]) -> List[List[float]]:
        """使用本地模型生成向量"""
        self._load_model()
        if self._model_type is None or self._model is None:
            raise EmbeddingError("Embedding 模型未成功加载")

        try:
            if self._model_type in ("api_fallback", "hash_fallback"):
                # 使用简单的哈希向量作为备选（用于开发测试）
                return self._embed_with_hash_fallback(texts)
            elif self._model_type == "flag":
                embeddings = cast(Any, self._model).encode(texts)
            else:
                embeddings = cast(Any, self._model).encode(texts, convert_to_numpy=True)

            # 确保返回的是 Python 列表
            if isinstance(embeddings, np.ndarray):
                embeddings = embeddings.tolist()

            return embeddings
        except Exception as e:
            raise EmbeddingError(f"向量化失败: {str(e)}")

    def _embed_with_hash_fallback(self, texts: List[str]) -> List[List[float]]:
        """
        使用哈希生成伪向量（仅用于开发测试）
        这不是真正的语义向量，但可以让系统运行起来
        """
        embeddings = []
        for text in texts:
            # 使用多个哈希函数生成伪向量
            hash_bytes = hashlib.sha512(text.encode()).digest()
            # 扩展到目标维度
            vector = []
            for i in range(self.dimension):
                # 使用不同的种子生成不同的值
                seed_text = f"{text}_{i}"
                h = hashlib.md5(seed_text.encode()).digest()
                # 转换为 -1 到 1 之间的浮点数
                val = (int.from_bytes(h[:4], "little") / (2**32)) * 2 - 1
                vector.append(val)
            # 归一化
            norm = np.sqrt(sum(v**2 for v in vector))
            if norm > 0:
                vector = [v / norm for v in vector]
            embeddings.append(vector)
        return embeddings

    def _embed_with_api(self, texts: List[str]) -> List[List[float]]:
        """使用 API 生成向量"""
        import httpx

        api_url = self.api_url
        if not api_url:
            raise EmbeddingError("未配置 EMBEDDING_API_URL，无法使用 API 生成向量")

        try:
            response = httpx.post(
                api_url,
                json={"texts": texts, "model": self.model_name},
                timeout=60.0,
            )
            response.raise_for_status()
            result = response.json()
            return result.get("embeddings", [])
        except Exception as e:
            raise EmbeddingError(f"API 调用失败: {str(e)}")

    def embed_text(self, text: str) -> List[float]:
        """
        将单个文本转换为向量

        Args:
            text: 输入文本

        Returns:
            向量列表 (维度为 EMBEDDING_DIMENSION)
        """
        if not text or not text.strip():
            raise EmbeddingError("输入文本不能为空")

        # 尝试从缓存获取
        if self.use_cache:
            cached = self._get_from_cache(text)
            if cached is not None:
                self._last_cache_hit = True
                return cached

        # 生成向量
        self._last_cache_hit = False
        embeddings = self.embed_batch([text])
        embedding = embeddings[0]

        # 存入缓存
        if self.use_cache:
            self._set_to_cache(text, embedding)

        return embedding

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """
        批量将文本转换为向量

        Args:
            texts: 输入文本列表

        Returns:
            向量列表的列表
        """
        if not texts:
            return []

        # 过滤空文本
        valid_texts = [t for t in texts if t and t.strip()]
        if not valid_texts:
            raise EmbeddingError("所有输入文本都为空")

        # 检查缓存，分离已缓存和未缓存的文本
        cached_results = {}
        uncached_texts = []
        uncached_indices = []

        if self.use_cache:
            for i, text in enumerate(valid_texts):
                cached = self._get_from_cache(text)
                if cached is not None:
                    cached_results[i] = cached
                else:
                    uncached_texts.append(text)
                    uncached_indices.append(i)
        else:
            uncached_texts = valid_texts
            uncached_indices = list(range(len(valid_texts)))

        # 生成未缓存文本的向量
        if uncached_texts:
            if self.api_url:
                new_embeddings = self._embed_with_api(uncached_texts)
            else:
                new_embeddings = self._embed_with_local_model(uncached_texts)

            # 存入缓存并合并结果
            for idx, text, embedding in zip(
                uncached_indices, uncached_texts, new_embeddings
            ):
                if self.use_cache:
                    self._set_to_cache(text, embedding)
                cached_results[idx] = embedding

        # 按原始顺序返回结果
        return [cached_results[i] for i in range(len(valid_texts))]

    def get_dimension(self) -> int:
        """获取向量维度"""
        return self.dimension

    def get_runtime_info(self) -> Dict[str, Any]:
        model_type = self._model_type
        if model_type is None:
            model_type = "api" if self.api_url else "unloaded"
        return {
            "model_name": self.model_name,
            "model_type": model_type,
            "cache_enabled": self.use_cache,
            "cache_hit": self._last_cache_hit,
            "offline_mode": settings.MODEL_OFFLINE,
            "api_mode": bool(self.api_url),
        }

    def clear_cache(self) -> None:
        """清空缓存"""
        if self._cache is not None:
            self._cache.clear()


# 全局服务实例
_embedding_service: Optional[EmbeddingService] = None


def get_embedding_service() -> EmbeddingService:
    """获取 Embedding 服务单例"""
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = EmbeddingService()
    return _embedding_service
