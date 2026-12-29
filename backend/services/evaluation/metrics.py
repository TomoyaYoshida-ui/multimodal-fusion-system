"""
评估指标计算模块

提供问答系统的评估指标计算功能，包括：
- 引用准确率 (Citation Accuracy)
- 忠实度 (Faithfulness)
- 答案相关性 (Answer Relevance)
- 完整性 (Completeness)
- 综合指标 (Overall Metrics)

支持两种计算方法：
1. 启发式方法（基于关键词匹配）
2. 语义相似度方法（如果可用）
"""

import re
import logging
import hashlib
from collections import OrderedDict
from typing import Any, Dict, List, Optional

from config.settings import settings
from .models import QAMetrics

logger = logging.getLogger(__name__)


class LRUCache:
    """简单的LRU缓存实现"""

    def __init__(self, capacity: int = 1000):
        self.capacity = capacity
        self.cache: OrderedDict = OrderedDict()

    def get(self, key: str) -> Optional[Any]:
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        return None

    def set(self, key: str, value: Any) -> None:
        if key in self.cache:
            self.cache.move_to_end(key)
        self.cache[key] = value
        if len(self.cache) > self.capacity:
            self.cache.popitem(last=False)

    def clear(self) -> None:
        self.cache.clear()


class QAMetricsCalculator:
    """问答评估指标计算器

    实现多种评估指标的计算，支持启发式和语义相似度两种方法。
    """

    def __init__(
        self,
        method: Optional[str] = None,
        cache_size: Optional[int] = None,
        citation_pattern: Optional[str] = None,
        min_keyword_length: Optional[int] = None,
        use_semantic_similarity: Optional[bool] = None,
        semantic_threshold: Optional[float] = None,
    ):
        """
        初始化评估指标计算器

        Args:
            method: 计算方法 ('heuristic' 或 'semantic')
            cache_size: 缓存大小
            citation_pattern: 引用匹配正则表达式
            min_keyword_length: 最小关键词长度
            use_semantic_similarity: 是否使用语义相似度
            semantic_threshold: 语义相似度阈值
        """
        self.method = method or settings.EVALUATION_METHOD
        self.citation_pattern = citation_pattern or settings.EVALUATION_CITATION_PATTERN
        self.min_keyword_length = min_keyword_length or settings.EVALUATION_MIN_KEYWORD_LENGTH
        self.use_semantic_similarity = (
            use_semantic_similarity
            if use_semantic_similarity is not None
            else settings.EVALUATION_USE_SEMANTIC_SIMILARITY
        )
        self.semantic_threshold = semantic_threshold or settings.EVALUATION_SEMANTIC_THRESHOLD
        self.completeness_keyword_ratio = settings.EVALUATION_COMPLETENESS_KEYWORD_RATIO

        cache_size = cache_size or settings.EVALUATION_CACHE_SIZE
        self._keyword_cache = LRUCache(cache_size)
        self._citation_cache = LRUCache(cache_size)
        self._semantic_cache = LRUCache(cache_size // 2)

        self._embedding_service = None

    @property
    def embedding_service(self):
        """懒加载嵌入服务（用于语义相似度计算）"""
        if self._embedding_service is None and self.use_semantic_similarity:
            try:
                from services.embedding.embedding_service import get_embedding_service

                self._embedding_service = get_embedding_service()
            except Exception as e:
                logger.warning(f"Failed to load embedding service: {e}")
                self.use_semantic_similarity = False
        return self._embedding_service

    def _get_cache_key(self, *args: str) -> str:
        """生成缓存键"""
        combined = "||".join(str(a) for a in args)
        return hashlib.md5(combined.encode("utf-8")).hexdigest()

    def _extract_keywords(self, text: str) -> List[str]:
        """
        从文本中提取关键词

        英文按空格和单词提取，中文使用字符bigram提取。

        Args:
            text: 输入文本

        Returns:
            关键词列表
        """
        cache_key = self._get_cache_key("keywords", text)
        cached = self._keyword_cache.get(cache_key)
        if cached is not None:
            return cached

        text_lower = text.lower()
        keywords = []

        stop_words = {
            "的", "了", "是", "在", "我", "有", "和", "就", "不", "人", "都", "一",
            "上", "也", "很", "到", "说", "要", "去", "你", "会", "着", "没有", "看", "好",
            "自己", "这", "那", "这个", "那个", "什么", "怎么", "为什么", "如何", "可以",
            "它们", "他们", "她们", "我们", "你们", "它", "他", "她",
            "进行", "通过", "使用", "基于", "以及", "等等", "能够", "可能", "应该",
            "一个", "一种", "一些", "一下", "一样", "一直", "因此", "所以", "但是",
            "然后", "然而", "虽然", "如果", "因为", "所以", "而且", "并且", "或者",
            "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
            "have", "has", "had", "do", "does", "did", "will", "would", "could",
            "should", "may", "might", "must", "shall", "can", "need", "dare",
            "and", "or", "but", "if", "because", "as", "until", "while", "of",
            "at", "by", "for", "with", "about", "between", "through", "during",
            "before", "after", "above", "below", "to", "from", "up", "down",
            "in", "out", "on", "off", "over", "under", "again", "further",
            "then", "once", "here", "there", "when", "where", "why", "how",
            "all", "both", "each", "few", "more", "most", "other", "some", "such",
            "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very",
        }

        english_words = re.findall(r"[a-zA-Z]{2,}", text_lower)
        for word in english_words:
            if word not in stop_words:
                keywords.append(word)

        chinese_chars = re.findall(r"[\u4e00-\u9fa5]+", text_lower)
        for chars in chinese_chars:
            if len(chars) >= 2:
                for i in range(len(chars) - 1):
                    bigram = chars[i:i+2]
                    if bigram not in stop_words:
                        keywords.append(bigram)
            elif len(chars) == 1 and chars not in stop_words:
                keywords.append(chars)

        result = list(dict.fromkeys(keywords))

        self._keyword_cache.set(cache_key, result)
        return result

    def _extract_citations(self, answer: str) -> List[int]:
        """
        从答案中提取引用的文档编号

        Args:
            answer: 答案文本

        Returns:
            引用的文档编号列表
        """
        cache_key = self._get_cache_key("citations", answer)
        cached = self._citation_cache.get(cache_key)
        if cached is not None:
            return cached

        citations = []
        for match in re.finditer(self.citation_pattern, answer):
            try:
                ref_num = int(match.group(1))
                citations.append(ref_num)
            except (ValueError, IndexError):
                continue

        self._citation_cache.set(cache_key, citations)
        return citations

    def _calculate_cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """计算余弦相似度"""
        if not vec1 or not vec2 or len(vec1) != len(vec2):
            return 0.0

        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        norm1 = sum(a * a for a in vec1) ** 0.5
        norm2 = sum(b * b for b in vec2) ** 0.5

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return dot_product / (norm1 * norm2)

    def _get_embedding(self, text: str) -> Optional[List[float]]:
        """获取文本的嵌入向量"""
        if not self.use_semantic_similarity or not self.embedding_service:
            return None

        cache_key = self._get_cache_key("embedding", text)
        cached = self._semantic_cache.get(cache_key)
        if cached is not None:
            return cached

        try:
            embedding = self.embedding_service.embed(text)
            if embedding:
                self._semantic_cache.set(cache_key, embedding)
            return embedding
        except Exception as e:
            logger.warning(f"Failed to get embedding: {e}")
            return None

    def calculate_citation_accuracy(self, answer: str, sources: List[Any]) -> float:
        """
        计算引用准确率

        检查答案中引用的来源是否真实存在于sources中。

        Args:
            answer: 答案文本
            sources: 来源列表（可以是SearchResult对象或字典）

        Returns:
            引用准确率 (0.0 - 1.0)
        """
        if not answer or not sources:
            return 0.0

        cited_refs = set(self._extract_citations(answer))
        total_citations = len(cited_refs)

        if total_citations == 0:
            return 0.0

        num_sources = len(sources)
        valid_citations = sum(1 for ref in cited_refs if 1 <= ref <= num_sources)

        return valid_citations / total_citations

    def calculate_faithfulness(self, answer: str, sources: List[Any]) -> float:
        """
        计算忠实度

        检查答案内容是否都能在sources中找到依据。
        基于关键词重叠度进行评估。

        Args:
            answer: 答案文本
            sources: 来源列表

        Returns:
            忠实度分数 (0.0 - 1.0)
        """
        if not answer or not sources:
            return 0.0

        source_contents = []
        for source in sources:
            if hasattr(source, "content"):
                source_contents.append(source.content)
            elif isinstance(source, dict):
                source_contents.append(source.get("content", ""))
            else:
                source_contents.append(str(source))

        context = "\n".join(source_contents)

        if self.method == "semantic" and self.use_semantic_similarity:
            return self._calculate_faithfulness_semantic(answer, context)

        return self._calculate_faithfulness_heuristic(answer, context)

    def _calculate_faithfulness_heuristic(self, answer: str, context: str) -> float:
        """基于关键词匹配的忠实度计算"""
        answer_keywords = set(self._extract_keywords(answer))
        context_keywords = set(self._extract_keywords(context))

        if not answer_keywords:
            return 0.0

        overlap = answer_keywords & context_keywords
        return len(overlap) / len(answer_keywords)

    def _calculate_faithfulness_semantic(self, answer: str, context: str) -> float:
        """基于语义相似度的忠实度计算"""
        answer_embedding = self._get_embedding(answer)
        context_embedding = self._get_embedding(context)

        if answer_embedding is None or context_embedding is None:
            return self._calculate_faithfulness_heuristic(answer, context)

        similarity = self._calculate_cosine_similarity(answer_embedding, context_embedding)
        return max(0.0, min(1.0, similarity))

    def calculate_answer_relevance(self, question: str, answer: str) -> float:
        """
        计算答案相关性

        检查答案是否回答了问题。
        基于问题关键词在答案中的覆盖率进行评估。

        Args:
            question: 问题文本
            answer: 答案文本

        Returns:
            答案相关性分数 (0.0 - 1.0)
        """
        if not question or not answer:
            return 0.0

        if self.method == "semantic" and self.use_semantic_similarity:
            return self._calculate_relevance_semantic(question, answer)

        return self._calculate_relevance_heuristic(question, answer)

    def _calculate_relevance_heuristic(self, question: str, answer: str) -> float:
        """基于关键词匹配的相关性计算"""
        question_keywords = set(self._extract_keywords(question))
        answer_keywords = set(self._extract_keywords(answer))

        if not question_keywords:
            return 0.0

        matched_keywords = question_keywords & answer_keywords
        return len(matched_keywords) / len(question_keywords)

    def _calculate_relevance_semantic(self, question: str, answer: str) -> float:
        """基于语义相似度的相关性计算"""
        question_embedding = self._get_embedding(question)
        answer_embedding = self._get_embedding(answer)

        if question_embedding is None or answer_embedding is None:
            return self._calculate_relevance_heuristic(question, answer)

        similarity = self._calculate_cosine_similarity(question_embedding, answer_embedding)
        return max(0.0, min(1.0, similarity))

    def calculate_completeness(self, answer: str, sources: List[Any]) -> float:
        """
        计算完整性

        检查答案是否覆盖了sources中的关键信息。
        基于来源关键词在答案中的覆盖率进行评估。

        Args:
            answer: 答案文本
            sources: 来源列表

        Returns:
            完整性分数 (0.0 - 1.0)
        """
        if not answer or not sources:
            return 0.0

        source_contents = []
        for source in sources:
            if hasattr(source, "content"):
                source_contents.append(source.content)
            elif isinstance(source, dict):
                source_contents.append(source.get("content", ""))
            else:
                source_contents.append(str(source))

        context = "\n".join(source_contents)

        if self.method == "semantic" and self.use_semantic_similarity:
            return self._calculate_completeness_semantic(answer, context)

        return self._calculate_completeness_heuristic(answer, context)

    def _calculate_completeness_heuristic(self, answer: str, context: str) -> float:
        """基于关键词匹配的完整性计算"""
        answer_keywords = set(self._extract_keywords(answer))
        context_keywords = set(self._extract_keywords(context))

        if not context_keywords:
            return 0.0

        keyword_counts = {}
        for kw in self._extract_keywords(context):
            keyword_counts[kw] = keyword_counts.get(kw, 0) + 1

        sorted_keywords = sorted(
            keyword_counts.items(), key=lambda x: x[1], reverse=True
        )
        top_n = max(1, int(len(sorted_keywords) * self.completeness_keyword_ratio))
        top_keywords = set(kw for kw, _ in sorted_keywords[:top_n])

        if not top_keywords:
            return 0.0

        covered = top_keywords & answer_keywords
        return len(covered) / len(top_keywords)

    def _calculate_completeness_semantic(self, answer: str, context: str) -> float:
        """基于语义相似度的完整性计算"""
        answer_embedding = self._get_embedding(answer)
        context_embedding = self._get_embedding(context)

        if answer_embedding is None or context_embedding is None:
            return self._calculate_completeness_heuristic(answer, context)

        similarity = self._calculate_cosine_similarity(answer_embedding, context_embedding)
        return max(0.0, min(1.0, similarity))

    def calculate_overall_metrics(
        self, question: str, answer: str, sources: List[Any]
    ) -> QAMetrics:
        """
        综合计算所有评估指标

        Args:
            question: 问题文本
            answer: 答案文本
            sources: 来源列表

        Returns:
            QAMetrics 对象，包含所有评估指标
        """
        if not settings.EVALUATION_ENABLED:
            return QAMetrics()

        citation_accuracy = self.calculate_citation_accuracy(answer, sources)
        faithfulness = self.calculate_faithfulness(answer, sources)
        answer_relevance = self.calculate_answer_relevance(question, answer)
        completeness = self.calculate_completeness(answer, sources)

        return QAMetrics(
            citation_accuracy=citation_accuracy,
            faithfulness=faithfulness,
            answer_relevance=answer_relevance,
            completeness=completeness,
        )

    def clear_cache(self) -> None:
        """清除所有缓存"""
        self._keyword_cache.clear()
        self._citation_cache.clear()
        self._semantic_cache.clear()

    def get_cache_stats(self) -> Dict[str, int]:
        """获取缓存统计信息"""
        return {
            "keyword_cache_size": len(self._keyword_cache.cache),
            "citation_cache_size": len(self._citation_cache.cache),
            "semantic_cache_size": len(self._semantic_cache.cache),
        }


_default_metrics_calculator: Optional[QAMetricsCalculator] = None


def get_metrics_calculator() -> QAMetricsCalculator:
    """获取评估指标计算器单例"""
    global _default_metrics_calculator
    if _default_metrics_calculator is None:
        _default_metrics_calculator = QAMetricsCalculator()
    return _default_metrics_calculator
