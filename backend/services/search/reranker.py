"""
Reranker Service - BGE-Reranker 重排序服务

实现检索结果的精细重排序功能

Requirements: 5.3
"""

from abc import ABC, abstractmethod
from typing import Any, List, Optional, Tuple, cast

from config.settings import settings
from services.search.reranker_loader import load_reranker_model


class RerankerError(Exception):
    """重排序相关错误"""

    pass


class RerankerInterface(ABC):
    """重排序器接口"""

    @abstractmethod
    def compute_scores(self, query: str, documents: List[str]) -> List[float]:
        """
        计算查询与文档的相关性分数

        Args:
            query: 查询文本
            documents: 文档列表

        Returns:
            相关性分数列表
        """
        pass

    @abstractmethod
    def rerank(
        self, query: str, documents: List[str], top_k: int = 5
    ) -> List[Tuple[int, float]]:
        """
        重排序文档

        Args:
            query: 查询文本
            documents: 文档列表
            top_k: 返回数量

        Returns:
            (原始索引, 分数) 列表，按分数降序排列
        """
        pass


class BGEReranker(RerankerInterface):
    """
    BGE-Reranker 重排序器

    使用 BAAI/bge-reranker-v2-m3 模型进行精细重排序

    Requirements: 5.3
    """

    def __init__(
        self, model_name: str = None, use_fp16: bool = False, device: str = None
    ):
        """
        初始化 BGE-Reranker

        Args:
            model_name: 模型名称
            use_fp16: 是否使用 FP16（GPU 加速）
            device: 运行设备
        """
        self.model_name = (
            model_name or settings.RERANKER_MODEL_PATH or settings.RERANKER_MODEL
        )
        self.use_fp16 = use_fp16
        self.device = device
        self._model: Any | None = None
        self._model_type: str | None = None

    def _load_model(self):
        """加载模型"""
        if self._model is not None:
            return

        try:
            self._model, self._model_type = load_reranker_model(self.model_name)
        except Exception as e:
            raise RerankerError(f"无法加载 Reranker 模型: {e}") from e

    def compute_scores(self, query: str, documents: List[str]) -> List[float]:
        """
        计算查询与文档的相关性分数

        Args:
            query: 查询文本
            documents: 文档列表

        Returns:
            相关性分数列表
        """
        if not documents:
            return []

        self._load_model()
        if self._model is None or self._model_type is None:
            raise RerankerError("Reranker 模型未成功加载")

        try:
            # 构建 query-document 对
            pairs = [(query, doc) for doc in documents]
            model = cast(Any, self._model)

            if self._model_type == "flag":
                scores = model.compute_score(pairs)
            elif self._model_type == "cross_encoder":
                scores = model.predict(pairs)
            else:
                raise RerankerError(f"未知的 Reranker 模型类型: {self._model_type}")

            # 确保返回列表
            if not isinstance(scores, list):
                if hasattr(scores, "tolist"):
                    scores = scores.tolist()
                else:
                    scores = [float(scores)]

            return [float(s) for s in scores]

        except Exception as e:
            raise RerankerError(f"计算重排序分数失败: {str(e)}")

    def rerank(
        self, query: str, documents: List[str], top_k: int = 5
    ) -> List[Tuple[int, float]]:
        """
        重排序文档

        Args:
            query: 查询文本
            documents: 文档列表
            top_k: 返回数量

        Returns:
            (原始索引, 分数) 列表，按分数降序排列
        """
        if not documents:
            return []

        scores = self.compute_scores(query, documents)

        # 创建 (索引, 分数) 对并排序
        indexed_scores = list(enumerate(scores))
        sorted_results = sorted(indexed_scores, key=lambda x: x[1], reverse=True)

        return sorted_results[:top_k]


class SimpleReranker(RerankerInterface):
    """
    简单重排序器（不使用模型）

    当没有安装 Reranker 模型时的回退方案
    基于原始分数进行排序
    """

    def compute_scores(self, query: str, documents: List[str]) -> List[float]:
        """
        简单的基于长度匹配的分数计算

        Args:
            query: 查询文本
            documents: 文档列表

        Returns:
            相关性分数列表
        """
        if not documents:
            return []

        query_words = set(query.lower().split())
        scores = []

        for doc in documents:
            doc_words = set(doc.lower().split())
            # 计算词重叠率
            overlap = len(query_words & doc_words)
            score = overlap / max(len(query_words), 1)
            scores.append(score)

        return scores

    def rerank(
        self, query: str, documents: List[str], top_k: int = 5
    ) -> List[Tuple[int, float]]:
        """
        简单重排序

        Args:
            query: 查询文本
            documents: 文档列表
            top_k: 返回数量

        Returns:
            (原始索引, 分数) 列表
        """
        scores = self.compute_scores(query, documents)
        indexed_scores = list(enumerate(scores))
        sorted_results = sorted(indexed_scores, key=lambda x: x[1], reverse=True)
        return sorted_results[:top_k]


def get_reranker(model_name: str = None) -> RerankerInterface:
    """
    获取重排序器实例

    优先使用 BGE-Reranker，如果不可用则回退到简单重排序器

    Args:
        model_name: 模型名称

    Returns:
        重排序器实例
    """
    try:
        return BGEReranker(model_name=model_name)
    except Exception:
        return SimpleReranker()


# 全局实例
_reranker: Optional[RerankerInterface] = None


def get_default_reranker() -> RerankerInterface:
    """获取默认重排序器单例"""
    global _reranker
    if _reranker is None:
        _reranker = get_reranker()
    return _reranker
