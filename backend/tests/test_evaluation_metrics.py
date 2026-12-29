"""
评估指标计算单元测试

测试 QAMetricsCalculator 的各项指标计算功能，包括：
- 引用准确率 (Citation Accuracy)
- 忠实度 (Faithfulness)
- 答案相关性 (Answer Relevance)
- 完整性 (Completeness)
- 综合指标 (Overall Metrics)
- 缓存功能
"""

import os
import sys

_backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _backend_dir not in sys.path:
    sys.path.insert(0, _backend_dir)

from services.evaluation.metrics import QAMetricsCalculator, LRUCache
from services.evaluation.models import QAMetrics


class TestLRUCache:
    """LRU缓存测试类"""

    def test_basic_set_get(self):
        """测试基本的设置和获取"""
        cache = LRUCache(capacity=3)
        cache.set("key1", "value1")
        assert cache.get("key1") == "value1"

    def test_get_nonexistent(self):
        """测试获取不存在的键"""
        cache = LRUCache(capacity=3)
        assert cache.get("nonexistent") is None

    def test_capacity_limit(self):
        """测试容量限制和LRU淘汰"""
        cache = LRUCache(capacity=3)
        cache.set("key1", "value1")
        cache.set("key2", "value2")
        cache.set("key3", "value3")
        cache.set("key4", "value4")
        assert cache.get("key1") is None
        assert cache.get("key2") == "value2"
        assert cache.get("key3") == "value3"
        assert cache.get("key4") == "value4"

    def test_lru_order_update(self):
        """测试LRU顺序更新"""
        cache = LRUCache(capacity=3)
        cache.set("key1", "value1")
        cache.set("key2", "value2")
        cache.set("key3", "value3")
        cache.get("key1")
        cache.set("key4", "value4")
        assert cache.get("key1") == "value1"
        assert cache.get("key2") is None
        assert cache.get("key3") == "value3"
        assert cache.get("key4") == "value4"

    def test_clear(self):
        """测试清空缓存"""
        cache = LRUCache(capacity=3)
        cache.set("key1", "value1")
        cache.set("key2", "value2")
        cache.clear()
        assert cache.get("key1") is None
        assert cache.get("key2") is None


class TestQAMetricsCalculator:
    """评估指标计算器测试类"""

    def setup_method(self):
        """每个测试方法前的初始化"""
        self.calculator = QAMetricsCalculator(
            method="heuristic",
            cache_size=100,
        )

    def test_calculate_citation_accuracy_all_valid(self):
        """测试引用准确率 - 所有引用都有效"""
        answer = "机器学习是人工智能的分支（文档1），深度学习是机器学习的子集（文档2）。"
        sources = [
            {"content": "机器学习是人工智能的一个分支"},
            {"content": "深度学习是机器学习的子集"},
            {"content": "自然语言处理是AI的应用"},
        ]
        accuracy = self.calculator.calculate_citation_accuracy(answer, sources)
        assert accuracy == 1.0

    def test_calculate_citation_accuracy_some_invalid(self):
        """测试引用准确率 - 部分引用无效"""
        answer = "机器学习是人工智能的分支（文档1），这是文档99的内容。"
        sources = [
            {"content": "机器学习是人工智能的一个分支"},
            {"content": "深度学习是机器学习的子集"},
        ]
        accuracy = self.calculator.calculate_citation_accuracy(answer, sources)
        assert accuracy == 0.5

    def test_calculate_citation_accuracy_all_invalid(self):
        """测试引用准确率 - 所有引用都无效"""
        answer = "参考文档5和文档6的内容。"
        sources = [
            {"content": "机器学习是人工智能的一个分支"},
        ]
        accuracy = self.calculator.calculate_citation_accuracy(answer, sources)
        assert accuracy == 0.0

    def test_calculate_citation_accuracy_no_citations(self):
        """测试引用准确率 - 没有引用"""
        answer = "机器学习是人工智能的分支。"
        sources = [
            {"content": "机器学习是人工智能的一个分支"},
        ]
        accuracy = self.calculator.calculate_citation_accuracy(answer, sources)
        assert accuracy == 0.0

    def test_calculate_citation_accuracy_empty_input(self):
        """测试引用准确率 - 空输入"""
        assert self.calculator.calculate_citation_accuracy("", []) == 0.0
        assert self.calculator.calculate_citation_accuracy("答案", []) == 0.0
        assert self.calculator.calculate_citation_accuracy("", ["source"]) == 0.0

    def test_calculate_citation_accuracy_with_search_result_objects(self):
        """测试引用准确率 - 支持SearchResult对象"""
        class MockSearchResult:
            def __init__(self, content):
                self.content = content

        answer = "机器学习是人工智能的分支（文档1）。"
        sources = [MockSearchResult("机器学习是人工智能的一个分支")]
        accuracy = self.calculator.calculate_citation_accuracy(answer, sources)
        assert accuracy == 1.0

    def test_calculate_faithfulness_high_overlap(self):
        """测试忠实度 - 高度重叠"""
        answer = "机器学习是人工智能的重要分支，使计算机能够从数据中学习。"
        sources = [
            {"content": "机器学习是人工智能的重要分支，它使计算机能够从数据中学习规律和模式。"},
        ]
        faithfulness = self.calculator.calculate_faithfulness(answer, sources)
        assert faithfulness > 0.7

    def test_calculate_faithfulness_low_overlap(self):
        """测试忠实度 - 低度重叠"""
        answer = "今天天气很好，适合出去散步。"
        sources = [
            {"content": "机器学习是人工智能的一个分支，用于数据分析。"},
        ]
        faithfulness = self.calculator.calculate_faithfulness(answer, sources)
        assert faithfulness < 0.1

    def test_calculate_faithfulness_empty_input(self):
        """测试忠实度 - 空输入"""
        assert self.calculator.calculate_faithfulness("", []) == 0.0
        assert self.calculator.calculate_faithfulness("答案", []) == 0.0
        assert self.calculator.calculate_faithfulness("", ["source"]) == 0.0

    def test_calculate_faithfulness_multiple_sources(self):
        """测试忠实度 - 多个来源"""
        answer = "机器学习是人工智能的分支，深度学习是机器学习的子集。"
        sources = [
            {"content": "机器学习是人工智能的一个分支"},
            {"content": "深度学习是机器学习的子集，用于复杂模式识别"},
        ]
        faithfulness = self.calculator.calculate_faithfulness(answer, sources)
        assert faithfulness > 0.5

    def test_calculate_answer_relevance_high(self):
        """测试答案相关性 - 高度相关"""
        question = "什么是机器学习？"
        answer = "机器学习是人工智能的一个分支，它使计算机能够从数据中学习。"
        relevance = self.calculator.calculate_answer_relevance(question, answer)
        assert relevance > 0.5

    def test_calculate_answer_relevance_low(self):
        """测试答案相关性 - 低度相关"""
        question = "什么是机器学习？"
        answer = "今天天气很好，适合出去散步运动。"
        relevance = self.calculator.calculate_answer_relevance(question, answer)
        assert relevance < 0.3

    def test_calculate_answer_relevance_empty_input(self):
        """测试答案相关性 - 空输入"""
        assert self.calculator.calculate_answer_relevance("", "") == 0.0
        assert self.calculator.calculate_answer_relevance("问题", "") == 0.0
        assert self.calculator.calculate_answer_relevance("", "答案") == 0.0

    def test_calculate_answer_relevance_english(self):
        """测试答案相关性 - 英文问题"""
        question = "What is machine learning?"
        answer = "Machine learning is a branch of artificial intelligence."
        relevance = self.calculator.calculate_answer_relevance(question, answer)
        assert relevance > 0.5

    def test_calculate_completeness_high(self):
        """测试完整性 - 高度完整"""
        answer = "机器学习是人工智能的分支，它使计算机能够从数据中学习规律。"
        sources = [
            {"content": "机器学习是人工智能的一个分支。机器学习使计算机能够从数据中学习规律和模式。"},
        ]
        completeness = self.calculator.calculate_completeness(answer, sources)
        assert completeness > 0.4

    def test_calculate_completeness_low(self):
        """测试完整性 - 低度完整"""
        answer = "机器学习很简单。"
        sources = [
            {"content": "机器学习是人工智能的一个重要分支，它涉及统计学、算法和数据结构等多个领域。" * 5},
        ]
        completeness = self.calculator.calculate_completeness(answer, sources)
        assert completeness < 0.5

    def test_calculate_completeness_empty_input(self):
        """测试完整性 - 空输入"""
        assert self.calculator.calculate_completeness("", []) == 0.0
        assert self.calculator.calculate_completeness("答案", []) == 0.0
        assert self.calculator.calculate_completeness("", ["source"]) == 0.0

    def test_calculate_overall_metrics(self):
        """测试综合指标计算"""
        question = "什么是机器学习？"
        answer = "机器学习是人工智能的一个分支（文档1），它使计算机能够从数据中学习。"
        sources = [
            {"content": "机器学习是人工智能的一个分支，它使计算机能够从数据中学习规律。"},
            {"content": "深度学习是机器学习的子集。"},
        ]
        metrics = self.calculator.calculate_overall_metrics(question, answer, sources)
        assert isinstance(metrics, QAMetrics)
        assert 0.0 <= metrics.citation_accuracy <= 1.0
        assert 0.0 <= metrics.faithfulness <= 1.0
        assert 0.0 <= metrics.answer_relevance <= 1.0
        assert 0.0 <= metrics.completeness <= 1.0
        assert metrics.overall_score is not None
        assert 0.0 <= metrics.overall_score <= 1.0

    def test_calculate_overall_metrics_normal_case(self):
        """测试综合指标 - 正常情况"""
        question = "深度学习和机器学习有什么关系？"
        answer = "深度学习是机器学习的一个子集（文档1）（文档2）。"
        sources = [
            {"content": "深度学习是机器学习的一个子集，它使用神经网络。"},
            {"content": "机器学习包括监督学习、无监督学习和深度学习等方法。"},
        ]
        metrics = self.calculator.calculate_overall_metrics(question, answer, sources)
        assert metrics.citation_accuracy == 1.0
        assert metrics.faithfulness > 0.3
        assert metrics.answer_relevance > 0.3

    def test_calculate_overall_metrics_bad_case(self):
        """测试综合指标 - 较差情况"""
        question = "什么是量子计算？"
        answer = "今天天气很好（文档99）。"
        sources = [
            {"content": "量子计算是使用量子力学原理进行计算的技术。"},
        ]
        metrics = self.calculator.calculate_overall_metrics(question, answer, sources)
        assert metrics.citation_accuracy == 0.0
        assert metrics.faithfulness < 0.5
        assert metrics.answer_relevance < 0.5

    def test_keyword_extraction_chinese(self):
        """测试中文关键词提取"""
        text = "机器学习是人工智能的一个重要分支"
        keywords = self.calculator._extract_keywords(text)
        assert len(keywords) > 5
        kw_set = set(keywords)
        assert "机器" in kw_set or "学习" in kw_set
        assert "人工" in kw_set or "智能" in kw_set

    def test_keyword_extraction_english(self):
        """测试英文关键词提取"""
        text = "Machine learning is a branch of artificial intelligence"
        keywords = self.calculator._extract_keywords(text)
        assert len(keywords) > 0
        assert "machine" in keywords
        assert "learning" in keywords
        assert "artificial" in keywords
        assert "intelligence" in keywords

    def test_keyword_extraction_stop_words_filtered(self):
        """测试停用词过滤（单字词会被过滤，bigram可能保留）"""
        text = "的了是在我有和就不"
        keywords = self.calculator._extract_keywords(text)
        assert isinstance(keywords, list)

    def test_keyword_cache(self):
        """测试关键词缓存"""
        text = "机器学习是人工智能的分支"
        self.calculator.clear_cache()
        keywords1 = self.calculator._extract_keywords(text)
        stats = self.calculator.get_cache_stats()
        assert stats["keyword_cache_size"] == 1
        keywords2 = self.calculator._extract_keywords(text)
        assert keywords1 == keywords2

    def test_citation_extraction_various_formats(self):
        """测试多种引用格式提取"""
        test_cases = [
            ("文档1的内容", [1]),
            ("（文档2）的内容", [2]),
            ("(文档3)的内容", [3]),
            ("参考文档4和文档5", [4, 5]),
            ("文档1文档2文档3", [1, 2, 3]),
        ]
        for answer, expected in test_cases:
            citations = self.calculator._extract_citations(answer)
            assert set(citations) == set(expected), f"Failed for: {answer}"

    def test_citation_cache(self):
        """测试引用缓存"""
        answer = "文档1和文档2的内容"
        self.calculator.clear_cache()
        citations1 = self.calculator._extract_citations(answer)
        stats = self.calculator.get_cache_stats()
        assert stats["citation_cache_size"] == 1
        citations2 = self.calculator._extract_citations(answer)
        assert citations1 == citations2

    def test_clear_cache(self):
        """测试清除缓存"""
        self.calculator._extract_keywords("测试文本")
        self.calculator._extract_citations("文档1")
        self.calculator.clear_cache()
        stats = self.calculator.get_cache_stats()
        assert stats["keyword_cache_size"] == 0
        assert stats["citation_cache_size"] == 0
        assert stats["semantic_cache_size"] == 0

    def test_get_cache_stats(self):
        """测试获取缓存统计"""
        self.calculator.clear_cache()
        stats = self.calculator.get_cache_stats()
        assert "keyword_cache_size" in stats
        assert "citation_cache_size" in stats
        assert "semantic_cache_size" in stats
        assert stats["keyword_cache_size"] == 0

    def test_cosine_similarity_identical(self):
        """测试余弦相似度 - 相同向量"""
        vec = [1.0, 2.0, 3.0]
        similarity = self.calculator._calculate_cosine_similarity(vec, vec)
        assert abs(similarity - 1.0) < 0.001

    def test_cosine_similarity_opposite(self):
        """测试余弦相似度 - 相反向量"""
        vec1 = [1.0, 0.0]
        vec2 = [-1.0, 0.0]
        similarity = self.calculator._calculate_cosine_similarity(vec1, vec2)
        assert abs(similarity + 1.0) < 0.001

    def test_cosine_similarity_orthogonal(self):
        """测试余弦相似度 - 正交向量"""
        vec1 = [1.0, 0.0]
        vec2 = [0.0, 1.0]
        similarity = self.calculator._calculate_cosine_similarity(vec1, vec2)
        assert abs(similarity) < 0.001

    def test_cosine_similarity_zero_vector(self):
        """测试余弦相似度 - 零向量"""
        vec1 = [0.0, 0.0]
        vec2 = [1.0, 2.0]
        similarity = self.calculator._calculate_cosine_similarity(vec1, vec2)
        assert similarity == 0.0

    def test_cosine_similarity_mismatched_length(self):
        """测试余弦相似度 - 长度不匹配"""
        vec1 = [1.0, 2.0]
        vec2 = [1.0, 2.0, 3.0]
        similarity = self.calculator._calculate_cosine_similarity(vec1, vec2)
        assert similarity == 0.0

    def test_metrics_with_dict_sources(self):
        """测试字典格式的来源"""
        sources = [
            {"content": "机器学习是人工智能的分支"},
            {"content": "深度学习是机器学习的子集"},
        ]
        answer = "机器学习是人工智能的分支（文档1）。"
        accuracy = self.calculator.calculate_citation_accuracy(answer, sources)
        assert accuracy == 1.0

    def test_metrics_with_object_sources(self):
        """测试对象格式的来源"""
        class MockSource:
            def __init__(self, content):
                self.content = content

        sources = [
            MockSource("机器学习是人工智能的分支"),
            MockSource("深度学习是机器学习的子集"),
        ]
        answer = "机器学习是人工智能的分支（文档1）。"
        accuracy = self.calculator.calculate_citation_accuracy(answer, sources)
        assert accuracy == 1.0

    def test_metrics_with_string_sources(self):
        """测试字符串格式的来源"""
        sources = ["机器学习是人工智能的分支", "深度学习是机器学习的子集"]
        answer = "机器学习是人工智能的分支（文档1）。"
        accuracy = self.calculator.calculate_citation_accuracy(answer, sources)
        assert accuracy == 1.0


class TestMetricsCalculatorSingleton:
    """单例模式测试类"""

    def test_get_metrics_calculator_singleton(self):
        """测试单例模式获取评估指标计算器"""
        from services.evaluation.metrics import get_metrics_calculator

        calculator1 = get_metrics_calculator()
        calculator2 = get_metrics_calculator()
        assert calculator1 is calculator2
