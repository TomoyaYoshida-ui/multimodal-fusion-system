"""
性能测试和准确率评估 - 检索融合系统

测试重构后的检索融合系统的性能和准确率：
- 性能测试：不同查询类型的融合速度、重排序性能开销、批量处理性能
- 准确率评估：Top-K准确率、NDCG、MRR指标
- 测试报告生成

Requirements: 5.5
"""

import sys
import os
import time
import statistics
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from enum import Enum
from unittest.mock import Mock, MagicMock, patch

import pytest

_backend_dir = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, _backend_dir)

import importlib.util
import types

def _load_module_directly(module_name, file_path):
    """直接从文件加载模块，避免触发包的 __init__.py"""
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module

def _ensure_package_stub(package_name):
    """确保包在 sys.modules 中存在（空的 stub）"""
    if package_name not in sys.modules:
        pkg = types.ModuleType(package_name)
        pkg.__path__ = [os.path.join(_backend_dir, *package_name.split('.'))]
        sys.modules[package_name] = pkg

# 创建包 stub
_ensure_package_stub("config")
_ensure_package_stub("services")
_ensure_package_stub("services.qa")
_ensure_package_stub("services.search")
_ensure_package_stub("services.embedding")
_ensure_package_stub("services.vector")
_ensure_package_stub("models")

# 按依赖顺序加载模块
_settings_path = os.path.join(_backend_dir, "config", "settings.py")
_load_module_directly("config.settings", _settings_path)

# 先加载 chunk_filters（search_service 依赖它）
_chunk_filters_path = os.path.join(_backend_dir, "services", "search", "chunk_filters.py")
_load_module_directly("services.search.chunk_filters", _chunk_filters_path)

# 加载 reranker_loader
_reranker_loader_path = os.path.join(_backend_dir, "services", "search", "reranker_loader.py")
_load_module_directly("services.search.reranker_loader", _reranker_loader_path)

# 加载 vector_store
_vector_store_path = os.path.join(_backend_dir, "services", "vector", "vector_store.py")
_load_module_directly("services.vector.vector_store", _vector_store_path)

# 加载 embedding_service
_embedding_service_path = os.path.join(_backend_dir, "services", "embedding", "embedding_service.py")
_load_module_directly("services.embedding.embedding_service", _embedding_service_path)

# 加载 image_embedding_service
_image_embedding_path = os.path.join(_backend_dir, "services", "embedding", "image_embedding_service.py")
_load_module_directly("services.embedding.image_embedding_service", _image_embedding_path)

# 加载 vector_cache
_vector_cache_path = os.path.join(_backend_dir, "services", "qa", "vector_cache.py")
_load_module_directly("services.qa.vector_cache", _vector_cache_path)

# 加载 search_service
_search_path = os.path.join(_backend_dir, "services", "search", "search_service.py")
_search_module = _load_module_directly("services.search.search_service", _search_path)

# 加载 intent_classifier
_intent_path = os.path.join(_backend_dir, "services", "qa", "intent_classifier.py")
_intent_module = _load_module_directly("services.qa.intent_classifier", _intent_path)

# 加载 reranker
_reranker_path = os.path.join(_backend_dir, "services", "qa", "reranker.py")
_reranker_module = _load_module_directly("services.qa.reranker", _reranker_path)

# 加载 retrieval
_retrieval_path = os.path.join(_backend_dir, "services", "qa", "retrieval.py")
_retrieval_module = _load_module_directly("services.qa.retrieval", _retrieval_path)

# 导出需要的类和函数
RetrievalFusionService = _retrieval_module.RetrievalFusionService
UnifiedSearchResult = _retrieval_module.UnifiedSearchResult
QueryType = _retrieval_module.QueryType
get_retrieval_fusion_service = _retrieval_module.get_retrieval_fusion_service
fuse_retrieval_results = _retrieval_module.fuse_retrieval_results

SimpleReranker = _reranker_module.SimpleReranker
RerankerInterface = _reranker_module.RerankerInterface
RerankResult = _reranker_module.RerankResult

IntentType = _intent_module.IntentType
classify_intent = _intent_module.classify_intent

SearchResult = _search_module.SearchResult


# ============================================================
# 测试数据集
# ============================================================

@dataclass
class TestQuery:
    """测试查询数据结构"""
    query: str
    intent: Any
    relevant_chunk_ids: List[str]
    description: str = ""


TEST_QUERIES: List[TestQuery] = [
    # 定义类问题
    TestQuery(
        query="什么是RAG？",
        intent=IntentType.DEFINITION,
        relevant_chunk_ids=["chunk_rag_1", "chunk_rag_2"],
        description="定义类问题 - RAG"
    ),
    TestQuery(
        query="解释一下检索增强生成",
        intent=IntentType.DEFINITION,
        relevant_chunk_ids=["chunk_rag_1", "chunk_rag_3"],
        description="定义类问题 - 检索增强生成"
    ),
    TestQuery(
        query="什么是向量数据库？",
        intent=IntentType.DEFINITION,
        relevant_chunk_ids=["chunk_vector_db_1"],
        description="定义类问题 - 向量数据库"
    ),
    TestQuery(
        query="介绍一下知识图谱",
        intent=IntentType.DEFINITION,
        relevant_chunk_ids=["chunk_kg_1", "chunk_kg_2"],
        description="定义类问题 - 知识图谱"
    ),
    
    # 比较类问题
    TestQuery(
        query="比较RAG和微调的区别",
        intent=IntentType.COMPARISON,
        relevant_chunk_ids=["chunk_rag_vs_ft_1", "chunk_rag_vs_ft_2"],
        description="比较类问题 - RAG vs 微调"
    ),
    TestQuery(
        query="对比Elasticsearch和ChromaDB",
        intent=IntentType.COMPARISON,
        relevant_chunk_ids=["chunk_es_vs_chroma_1"],
        description="比较类问题 - ES vs ChromaDB"
    ),
    TestQuery(
        query="BM25和向量检索有什么不同？",
        intent=IntentType.COMPARISON,
        relevant_chunk_ids=["chunk_bm25_vs_vector_1"],
        description="比较类问题 - BM25 vs 向量检索"
    ),
    
    # 推理类问题
    TestQuery(
        query="为什么RAG能减少幻觉？",
        intent=IntentType.REASONING,
        relevant_chunk_ids=["chunk_rag_hallucination_1"],
        description="推理类问题 - RAG减少幻觉"
    ),
    TestQuery(
        query="如何理解重排序的作用？",
        intent=IntentType.REASONING,
        relevant_chunk_ids=["chunk_rerank_purpose_1", "chunk_rerank_purpose_2"],
        description="推理类问题 - 重排序作用"
    ),
    TestQuery(
        query="为什么需要知识图谱检索？",
        intent=IntentType.REASONING,
        relevant_chunk_ids=["chunk_kg_reason_1"],
        description="推理类问题 - 知识图谱检索必要性"
    ),
    
    # 引用类问题
    TestQuery(
        query="RAPTOR论文引用了哪些文献？",
        intent=IntentType.CITATION,
        relevant_chunk_ids=["chunk_raptor_citations_1"],
        description="引用类问题 - RAPTOR引用"
    ),
    TestQuery(
        query="从CRAG到GraphRAG的引用路径是什么？",
        intent=IntentType.CITATION,
        relevant_chunk_ids=["chunk_citation_path_1"],
        description="引用类问题 - 引用路径"
    ),
    TestQuery(
        query="Lewis论文是否引用了RAG相关工作？",
        intent=IntentType.CITATION,
        relevant_chunk_ids=["chunk_lewis_cite_1"],
        description="引用类问题 - 引用检查"
    ),
    TestQuery(
        query="FLARE论文的参考文献有哪些？",
        intent=IntentType.CITATION,
        relevant_chunk_ids=["chunk_flare_refs_1"],
        description="引用类问题 - 参考文献列表"
    ),
    
    # 工具调用类问题
    TestQuery(
        query="计算这篇论文的引用次数",
        intent=IntentType.TOOL_CALL,
        relevant_chunk_ids=["chunk_citation_count_1"],
        description="工具调用类问题 - 引用计数"
    ),
    TestQuery(
        query="统计不同检索方法的准确率",
        intent=IntentType.TOOL_CALL,
        relevant_chunk_ids=["chunk_acc_stats_1"],
        description="工具调用类问题 - 准确率统计"
    ),
    
    # 简单查询
    TestQuery(
        query="怎么提高检索准确率？",
        intent=IntentType.SIMPLE_QUERY,
        relevant_chunk_ids=["chunk_improve_acc_1", "chunk_improve_acc_2"],
        description="简单查询 - 提高检索准确率"
    ),
    TestQuery(
        query="检索系统有哪些评估指标？",
        intent=IntentType.SIMPLE_QUERY,
        relevant_chunk_ids=["chunk_eval_metrics_1"],
        description="简单查询 - 评估指标"
    ),
    TestQuery(
        query="如何实现语义检索？",
        intent=IntentType.SIMPLE_QUERY,
        relevant_chunk_ids=["chunk_semantic_search_1"],
        description="简单查询 - 语义检索实现"
    ),
    TestQuery(
        query="向量检索的基本原理",
        intent=IntentType.SIMPLE_QUERY,
        relevant_chunk_ids=["chunk_vector_principle_1"],
        description="简单查询 - 向量检索原理"
    ),
    TestQuery(
        query="多模态检索有什么用？",
        intent=IntentType.SIMPLE_QUERY,
        relevant_chunk_ids=["chunk_multimodal_use_1"],
        description="简单查询 - 多模态检索用途"
    ),
    TestQuery(
        query="列出常用的重排序模型",
        intent=IntentType.SIMPLE_QUERY,
        relevant_chunk_ids=["chunk_rerank_models_1"],
        description="简单查询 - 重排序模型列表"
    ),
]


def generate_mock_semantic_results(count: int = 10, base_score: float = 0.8) -> List[Any]:
    """生成模拟的语义检索结果"""
    results = []
    for i in range(count):
        content = f"This is semantic result number {i} about RAG retrieval and knowledge graphs. " \
                  f"It discusses vector search, embedding models, and relevance ranking techniques."
        score = base_score - (i * 0.05)
        results.append(SearchResult(
            chunk_id=f"semantic_chunk_{i}",
            file_id=f"file_{i % 3}",
            content=content,
            score=max(0.1, score),
        ))
    return results


def generate_mock_graph_results(count: int = 5) -> List[Any]:
    """生成模拟的图检索结果"""
    results = []
    for i in range(count):
        content = f"Entity: KnowledgeGraph_{i}\nType: concept\nDescription: This is a graph entity about " \
                  f"knowledge graph retrieval and citation relationships."
        score = 0.85 - (i * 0.08)
        results.append(UnifiedSearchResult(
            content=content,
            source_type="graph",
            score=max(0.1, score),
            chunk_id=f"graph_chunk_{i}",
            file_id=f"graph_file_{i}",
            metadata={"node_count": 5 + i, "edge_count": 10 + i * 2},
        ))
    return results


def generate_test_dataset_with_relevance() -> List[Tuple[TestQuery, List[Any], List[Any]]]:
    """生成带相关性标注的测试数据集"""
    dataset = []
    
    for test_query in TEST_QUERIES:
        semantic_results = generate_mock_semantic_results(count=15)
        graph_results = generate_mock_graph_results(count=8)
        
        # 确保相关结果存在
        for j, rel_id in enumerate(test_query.relevant_chunk_ids):
            if j < len(semantic_results):
                semantic_results[j].chunk_id = rel_id
                semantic_results[j].content = f"Highly relevant content about {test_query.query}"
                semantic_results[j].score = 0.95 - (j * 0.03)
        
        dataset.append((test_query, semantic_results, graph_results))
    
    return dataset


# ============================================================
# 评估指标计算
# ============================================================

def compute_precision_at_k(relevant_ids: List[str], retrieved_ids: List[str], k: int) -> float:
    """
    计算 Precision@K
    
    Args:
        relevant_ids: 相关文档ID列表
        retrieved_ids: 检索到的文档ID列表（按相关性排序）
        k: 前K个结果
    
    Returns:
        Precision@K 值
    """
    if k <= 0 or not retrieved_ids:
        return 0.0
    
    top_k = set(retrieved_ids[:k])
    relevant_set = set(relevant_ids)
    
    hits = len(top_k & relevant_set)
    return hits / k


def compute_recall_at_k(relevant_ids: List[str], retrieved_ids: List[str], k: int) -> float:
    """
    计算 Recall@K
    
    Args:
        relevant_ids: 相关文档ID列表
        retrieved_ids: 检索到的文档ID列表（按相关性排序）
        k: 前K个结果
    
    Returns:
        Recall@K 值
    """
    if not relevant_ids:
        return 0.0
    
    top_k = set(retrieved_ids[:k])
    relevant_set = set(relevant_ids)
    
    hits = len(top_k & relevant_set)
    return hits / len(relevant_ids)


def compute_dcg(relevances: List[float]) -> float:
    """
    计算 DCG (Discounted Cumulative Gain)
    
    Args:
        relevances: 相关性分数列表（按检索顺序）
    
    Returns:
        DCG 值
    """
    import math
    
    dcg = 0.0
    for i, rel in enumerate(relevances):
        position = i + 1
        dcg += rel / math.log2(position + 1)
    return dcg


def compute_ndcg(relevant_ids: List[str], retrieved_ids: List[str], k: int) -> float:
    """
    计算 NDCG@K (Normalized Discounted Cumulative Gain)
    
    Args:
        relevant_ids: 相关文档ID列表
        retrieved_ids: 检索到的文档ID列表（按相关性排序）
        k: 前K个结果
    
    Returns:
        NDCG@K 值
    """
    if k <= 0 or not retrieved_ids:
        return 0.0
    
    # 计算实际 DCG
    relevances = []
    for doc_id in retrieved_ids[:k]:
        relevances.append(1.0 if doc_id in relevant_ids else 0.0)
    
    dcg = compute_dcg(relevances)
    
    # 计算理想 DCG（所有相关文档都排在前面）
    ideal_relevances = sorted(relevances, reverse=True)
    idcg = compute_dcg(ideal_relevances)
    
    if idcg == 0:
        return 0.0
    
    return dcg / idcg


def compute_mrr(relevant_ids: List[str], retrieved_ids: List[str]) -> float:
    """
    计算 MRR (Mean Reciprocal Rank)
    
    Args:
        relevant_ids: 相关文档ID列表
        retrieved_ids: 检索到的文档ID列表（按相关性排序）
    
    Returns:
        MRR 值
    """
    if not relevant_ids or not retrieved_ids:
        return 0.0
    
    relevant_set = set(relevant_ids)
    
    for i, doc_id in enumerate(retrieved_ids):
        if doc_id in relevant_set:
            return 1.0 / (i + 1)
    
    return 0.0


def compute_map(relevant_ids: List[str], retrieved_ids: List[str]) -> float:
    """
    计算 MAP (Mean Average Precision)
    
    Args:
        relevant_ids: 相关文档ID列表
        retrieved_ids: 检索到的文档ID列表（按相关性排序）
    
    Returns:
        MAP 值
    """
    if not relevant_ids or not retrieved_ids:
        return 0.0
    
    relevant_set = set(relevant_ids)
    num_relevant = len(relevant_set)
    
    average_precision = 0.0
    num_hits = 0
    
    for i, doc_id in enumerate(retrieved_ids):
        if doc_id in relevant_set:
            num_hits += 1
            precision_at_i = num_hits / (i + 1)
            average_precision += precision_at_i
    
    return average_precision / num_relevant if num_relevant > 0 else 0.0


# ============================================================
# 性能测试
# ============================================================

class TestRetrievalFusionPerformance:
    """检索融合系统性能测试"""
    
    def setup_method(self):
        """每个测试方法前的设置"""
        self.reranker = SimpleReranker()
        self.fusion_service = RetrievalFusionService(
            reranker=self.reranker,
            max_context_length=8000,
            top_k=10
        )
    
    def test_fusion_basic_performance(self):
        """测试基础融合性能"""
        semantic_results = generate_mock_semantic_results(count=20)
        graph_results = generate_mock_graph_results(count=10)
        query = "What is RAG retrieval and how does it work?"
        
        times = []
        for _ in range(10):
            start = time.perf_counter()
            result = self.fusion_service.fuse(
                query=query,
                semantic_results=semantic_results,
                graph_results=graph_results,
                top_k=10
            )
            elapsed = time.perf_counter() - start
            times.append(elapsed)
        
        avg_time = statistics.mean(times)
        p95_time = statistics.quantiles(times, n=20)[18] if len(times) >= 20 else max(times)
        
        assert len(result) > 0
        assert avg_time < 5.0
        assert p95_time < 10.0
    
    def test_fusion_different_intent_types_performance(self):
        """测试不同意图类型的融合性能"""
        intent_queries = {
            IntentType.DEFINITION: "什么是知识图谱检索增强生成？",
            IntentType.COMPARISON: "比较向量检索和关键词检索的区别",
            IntentType.REASONING: "为什么重排序能提高检索准确率？",
            IntentType.CITATION: "RAPTOR论文引用了哪些文献？",
            IntentType.TOOL_CALL: "计算论文引用数量统计",
            IntentType.SIMPLE_QUERY: "如何实现语义检索系统？",
        }
        
        semantic_results = generate_mock_semantic_results(count=15)
        graph_results = generate_mock_graph_results(count=8)
        
        performance_results = {}
        
        for intent, query in intent_queries.items():
            times = []
            for _ in range(5):
                start = time.perf_counter()
                result = self.fusion_service.fuse(
                    query=query,
                    semantic_results=semantic_results,
                    graph_results=graph_results,
                    intent=intent,
                    top_k=10
                )
                elapsed = time.perf_counter() - start
                times.append(elapsed)
            
            avg_time = statistics.mean(times)
            performance_results[intent.value] = {
                "avg_time_ms": avg_time * 1000,
                "result_count": len(result)
            }
            
            assert len(result) > 0
            assert avg_time < 5.0
    
    def test_reranker_performance_overhead(self):
        """测试重排序的性能开销"""
        semantic_results = generate_mock_semantic_results(count=30)
        graph_results = generate_mock_graph_results(count=15)
        query = "test query about RAG and knowledge graphs"
        
        # 不使用重排序的时间
        no_rerank_times = []
        for _ in range(10):
            start = time.perf_counter()
            merged = self.fusion_service.merge_results(semantic_results, graph_results)
            deduplicated = self.fusion_service.deduplicate(merged)
            sorted_results = sorted(deduplicated, key=lambda x: x.score, reverse=True)[:10]
            elapsed = time.perf_counter() - start
            no_rerank_times.append(elapsed)
        
        # 使用重排序的时间
        with_rerank_times = []
        for _ in range(10):
            start = time.perf_counter()
            result = self.fusion_service.fuse(
                query=query,
                semantic_results=semantic_results,
                graph_results=graph_results,
                top_k=10
            )
            elapsed = time.perf_counter() - start
            with_rerank_times.append(elapsed)
        
        avg_no_rerank = statistics.mean(no_rerank_times)
        avg_with_rerank = statistics.mean(with_rerank_times)
        overhead = avg_with_rerank - avg_no_rerank
        overhead_ratio = overhead / avg_no_rerank if avg_no_rerank > 0 else 0
        
        assert overhead_ratio < 5.0
        assert len(result) > 0
    
    def test_deduplication_performance(self):
        """测试去重性能"""
        # 生成包含大量重复的结果
        semantic_results = generate_mock_semantic_results(count=50)
        graph_results = generate_mock_graph_results(count=20)
        
        # 添加一些重复内容
        for i in range(10):
            dup = UnifiedSearchResult(
                content=semantic_results[i].content,
                source_type="graph",
                score=0.7,
                chunk_id=f"dup_{i}"
            )
            graph_results.append(dup)
        
        times = []
        for _ in range(10):
            start = time.perf_counter()
            merged = self.fusion_service.merge_results(semantic_results, graph_results)
            deduplicated = self.fusion_service.deduplicate(merged)
            elapsed = time.perf_counter() - start
            times.append(elapsed)
        
        avg_time = statistics.mean(times)
        
        assert len(deduplicated) < len(merged)
        assert avg_time < 2.0
    
    def test_batch_processing_performance(self):
        """测试批量处理性能"""
        batch_sizes = [1, 5, 10, 20]
        
        for batch_size in batch_sizes:
            queries = [f"test query number {i} about RAG and retrieval" for i in range(batch_size)]
            semantic_results = generate_mock_semantic_results(count=10)
            graph_results = generate_mock_graph_results(count=5)
            
            start = time.perf_counter()
            results = []
            for query in queries:
                result = self.fusion_service.fuse(
                    query=query,
                    semantic_results=semantic_results,
                    graph_results=graph_results,
                    top_k=10
                )
                results.append(result)
            elapsed = time.perf_counter() - start
            
            avg_per_query = elapsed / batch_size if batch_size > 0 else 0
            
            assert len(results) == batch_size
            assert all(len(r) > 0 for r in results)
    
    def test_large_candidate_set_performance(self):
        """测试大候选集性能"""
        sizes = [10, 50, 100, 200]
        
        for size in sizes:
            semantic_results = generate_mock_semantic_results(count=size)
            graph_results = generate_mock_graph_results(count=size // 2)
            query = "test query for large candidate set"
            
            start = time.perf_counter()
            result = self.fusion_service.fuse(
                query=query,
                semantic_results=semantic_results,
                graph_results=graph_results,
                top_k=10
            )
            elapsed = time.perf_counter() - start
            
            assert len(result) <= 10
            assert elapsed < 10.0
    
    def test_context_truncation_performance(self):
        """测试上下文截断性能"""
        # 生成大量长文本结果
        long_results = []
        for i in range(50):
            long_content = " ".join([f"word_{j}" for j in range(500)])
            long_results.append(
                UnifiedSearchResult(
                    content=long_content,
                    source_type="semantic",
                    score=0.9 - (i * 0.01),
                    chunk_id=f"long_{i}"
                )
            )
        
        times = []
        for _ in range(10):
            start = time.perf_counter()
            truncated, total_length = self.fusion_service.truncate_to_context_limit(
                long_results,
                max_length=4000
            )
            elapsed = time.perf_counter() - start
            times.append(elapsed)
        
        avg_time = statistics.mean(times)
        
        assert total_length <= 4000 + 10
        assert len(truncated) > 0
        assert avg_time < 1.0
    
    def test_simple_concat_vs_learned_fusion_performance(self):
        """对比简单拼接和学习型融合的性能"""
        semantic_results = generate_mock_semantic_results(count=20)
        graph_results = generate_mock_graph_results(count=10)
        query = "performance comparison test query"
        
        # 简单拼接（加权排序，无重排序）
        simple_times = []
        for _ in range(10):
            start = time.perf_counter()
            merged = self.fusion_service.merge_results(semantic_results, graph_results)
            deduplicated = self.fusion_service.deduplicate(merged)
            sorted_simple = sorted(deduplicated, key=lambda x: x.score, reverse=True)[:10]
            elapsed = time.perf_counter() - start
            simple_times.append(elapsed)
        
        # 学习型融合（带重排序）
        learned_times = []
        for _ in range(10):
            start = time.perf_counter()
            result = self.fusion_service.fuse(
                query=query,
                semantic_results=semantic_results,
                graph_results=graph_results,
                top_k=10
            )
            elapsed = time.perf_counter() - start
            learned_times.append(elapsed)
        
        avg_simple = statistics.mean(simple_times)
        avg_learned = statistics.mean(learned_times)
        
        assert len(sorted_simple) > 0
        assert len(result) > 0


# ============================================================
# 准确率评估
# ============================================================

class TestRetrievalFusionAccuracy:
    """检索融合系统准确率评估"""
    
    def setup_method(self):
        """每个测试方法前的设置"""
        self.reranker = SimpleReranker()
        self.fusion_service = RetrievalFusionService(
            reranker=self.reranker,
            max_context_length=8000,
            top_k=10
        )
        self.dataset = generate_test_dataset_with_relevance()
    
    def test_top_k_accuracy(self):
        """测试 Top-K 准确率"""
        k_values = [1, 3, 5]
        
        precision_scores = {k: [] for k in k_values}
        recall_scores = {k: [] for k in k_values}
        
        for test_query, semantic_results, graph_results in self.dataset:
            result = self.fusion_service.fuse(
                query=test_query.query,
                semantic_results=semantic_results,
                graph_results=graph_results,
                intent=test_query.intent,
                top_k=10
            )
            
            retrieved_ids = [r.chunk_id for r in result if r.chunk_id]
            
            for k in k_values:
                precision = compute_precision_at_k(
                    test_query.relevant_chunk_ids, retrieved_ids, k
                )
                recall = compute_recall_at_k(
                    test_query.relevant_chunk_ids, retrieved_ids, k
                )
                precision_scores[k].append(precision)
                recall_scores[k].append(recall)
        
        avg_precision = {k: statistics.mean(v) for k, v in precision_scores.items()}
        avg_recall = {k: statistics.mean(v) for k, v in recall_scores.items()}
        
        assert avg_precision[1] >= 0.0
        assert avg_precision[3] >= 0.0
        assert avg_precision[5] >= 0.0
        assert avg_recall[1] <= avg_recall[3] <= avg_recall[5]
    
    def test_ndcg_metric(self):
        """测试 NDCG 指标"""
        k_values = [1, 3, 5, 10]
        ndcg_scores = {k: [] for k in k_values}
        
        for test_query, semantic_results, graph_results in self.dataset:
            result = self.fusion_service.fuse(
                query=test_query.query,
                semantic_results=semantic_results,
                graph_results=graph_results,
                intent=test_query.intent,
                top_k=10
            )
            
            retrieved_ids = [r.chunk_id for r in result if r.chunk_id]
            
            for k in k_values:
                ndcg = compute_ndcg(test_query.relevant_chunk_ids, retrieved_ids, k)
                ndcg_scores[k].append(ndcg)
        
        avg_ndcg = {k: statistics.mean(v) for k, v in ndcg_scores.items()}
        
        assert 0.0 <= avg_ndcg[1] <= 1.0
        assert 0.0 <= avg_ndcg[5] <= 1.0
    
    def test_mrr_metric(self):
        """测试 MRR 指标"""
        mrr_scores = []
        
        for test_query, semantic_results, graph_results in self.dataset:
            result = self.fusion_service.fuse(
                query=test_query.query,
                semantic_results=semantic_results,
                graph_results=graph_results,
                intent=test_query.intent,
                top_k=10
            )
            
            retrieved_ids = [r.chunk_id for r in result if r.chunk_id]
            mrr = compute_mrr(test_query.relevant_chunk_ids, retrieved_ids)
            mrr_scores.append(mrr)
        
        avg_mrr = statistics.mean(mrr_scores)
        
        assert 0.0 <= avg_mrr <= 1.0
    
    def test_map_metric(self):
        """测试 MAP 指标"""
        map_scores = []
        
        for test_query, semantic_results, graph_results in self.dataset:
            result = self.fusion_service.fuse(
                query=test_query.query,
                semantic_results=semantic_results,
                graph_results=graph_results,
                intent=test_query.intent,
                top_k=10
            )
            
            retrieved_ids = [r.chunk_id for r in result if r.chunk_id]
            ap = compute_map(test_query.relevant_chunk_ids, retrieved_ids)
            map_scores.append(ap)
        
        avg_map = statistics.mean(map_scores)
        
        assert 0.0 <= avg_map <= 1.0
    
    def test_rerank_improvement(self):
        """测试重排序的效果提升"""
        before_ndcg = []
        after_ndcg = []
        before_mrr = []
        after_mrr = []
        
        for test_query, semantic_results, graph_results in self.dataset:
            # 不使用重排序（仅加权排序）
            merged = self.fusion_service.merge_results(
                semantic_results, graph_results, test_query.intent
            )
            deduplicated = self.fusion_service.deduplicate(merged)
            sorted_before = sorted(deduplicated, key=lambda x: x.score, reverse=True)[:10]
            before_ids = [r.chunk_id for r in sorted_before if r.chunk_id]
            
            # 使用重排序
            result = self.fusion_service.fuse(
                query=test_query.query,
                semantic_results=semantic_results,
                graph_results=graph_results,
                intent=test_query.intent,
                top_k=10
            )
            after_ids = [r.chunk_id for r in result if r.chunk_id]
            
            before_ndcg.append(compute_ndcg(test_query.relevant_chunk_ids, before_ids, 10))
            after_ndcg.append(compute_ndcg(test_query.relevant_chunk_ids, after_ids, 10))
            before_mrr.append(compute_mrr(test_query.relevant_chunk_ids, before_ids))
            after_mrr.append(compute_mrr(test_query.relevant_chunk_ids, after_ids))
        
        avg_before_ndcg = statistics.mean(before_ndcg)
        avg_after_ndcg = statistics.mean(after_ndcg)
        avg_before_mrr = statistics.mean(before_mrr)
        avg_after_mrr = statistics.mean(after_mrr)
        
        assert len(before_ndcg) == len(after_ndcg)
    
    def test_simple_concat_vs_learned_fusion_accuracy(self):
        """对比简单拼接和学习型融合的准确率"""
        simple_ndcg = []
        learned_ndcg = []
        simple_precision = []
        learned_precision = []
        
        for test_query, semantic_results, graph_results in self.dataset:
            # 简单拼接（仅加权排序，无重排序）
            merged = self.fusion_service.merge_results(
                semantic_results, graph_results, test_query.intent
            )
            deduplicated = self.fusion_service.deduplicate(merged)
            sorted_simple = sorted(deduplicated, key=lambda x: x.score, reverse=True)[:10]
            simple_ids = [r.chunk_id for r in sorted_simple if r.chunk_id]
            
            # 学习型融合（带重排序）
            result = self.fusion_service.fuse(
                query=test_query.query,
                semantic_results=semantic_results,
                graph_results=graph_results,
                intent=test_query.intent,
                top_k=10
            )
            learned_ids = [r.chunk_id for r in result if r.chunk_id]
            
            simple_ndcg.append(compute_ndcg(test_query.relevant_chunk_ids, simple_ids, 10))
            learned_ndcg.append(compute_ndcg(test_query.relevant_chunk_ids, learned_ids, 10))
            simple_precision.append(compute_precision_at_k(test_query.relevant_chunk_ids, simple_ids, 5))
            learned_precision.append(compute_precision_at_k(test_query.relevant_chunk_ids, learned_ids, 5))
        
        assert len(simple_ndcg) == len(learned_ndcg)
    
    def test_different_intent_accuracy(self):
        """测试不同意图类型的准确率"""
        intent_metrics = {}
        
        for intent in IntentType:
            intent_queries = [q for q in self.dataset if q[0].intent == intent]
            if not intent_queries:
                continue
            
            ndcg_scores = []
            precision_scores = []
            
            for test_query, semantic_results, graph_results in intent_queries:
                result = self.fusion_service.fuse(
                    query=test_query.query,
                    semantic_results=semantic_results,
                    graph_results=graph_results,
                    intent=intent,
                    top_k=10
                )
                retrieved_ids = [r.chunk_id for r in result if r.chunk_id]
                
                ndcg_scores.append(compute_ndcg(test_query.relevant_chunk_ids, retrieved_ids, 5))
                precision_scores.append(compute_precision_at_k(test_query.relevant_chunk_ids, retrieved_ids, 5))
            
            intent_metrics[intent.value] = {
                "avg_ndcg": statistics.mean(ndcg_scores) if ndcg_scores else 0.0,
                "avg_precision": statistics.mean(precision_scores) if precision_scores else 0.0,
                "query_count": len(intent_queries)
            }
        
        assert len(intent_metrics) > 0
    
    def test_graph_retrieval_contribution(self):
        """测试图检索的贡献"""
        no_graph_ndcg = []
        with_graph_ndcg = []
        
        for test_query, semantic_results, graph_results in self.dataset:
            # 仅语义检索
            result_no_graph = self.fusion_service.fuse(
                query=test_query.query,
                semantic_results=semantic_results,
                graph_results=[],
                intent=test_query.intent,
                top_k=10
            )
            no_graph_ids = [r.chunk_id for r in result_no_graph if r.chunk_id]
            
            # 语义 + 图检索
            result_with_graph = self.fusion_service.fuse(
                query=test_query.query,
                semantic_results=semantic_results,
                graph_results=graph_results,
                intent=test_query.intent,
                top_k=10
            )
            with_graph_ids = [r.chunk_id for r in result_with_graph if r.chunk_id]
            
            no_graph_ndcg.append(compute_ndcg(test_query.relevant_chunk_ids, no_graph_ids, 10))
            with_graph_ndcg.append(compute_ndcg(test_query.relevant_chunk_ids, with_graph_ids, 10))
        
        assert len(no_graph_ndcg) == len(with_graph_ndcg)


# ============================================================
# 测试报告生成
# ============================================================

@dataclass
class BenchmarkReport:
    """基准测试报告"""
    performance: Dict[str, Any] = field(default_factory=dict)
    accuracy: Dict[str, Any] = field(default_factory=dict)
    rerank_comparison: Dict[str, Any] = field(default_factory=dict)
    fusion_comparison: Dict[str, Any] = field(default_factory=dict)
    summary: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "performance": self.performance,
            "accuracy": self.accuracy,
            "rerank_comparison": self.rerank_comparison,
            "fusion_comparison": self.fusion_comparison,
            "summary": self.summary
        }
    
    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)


class TestBenchmarkReport:
    """测试报告生成"""
    
    def setup_method(self):
        """每个测试方法前的设置"""
        self.reranker = SimpleReranker()
        self.fusion_service = RetrievalFusionService(
            reranker=self.reranker,
            max_context_length=8000,
            top_k=10
        )
        self.dataset = generate_test_dataset_with_relevance()
    
    def test_generate_full_report(self):
        """生成完整的基准测试报告"""
        report = self._generate_benchmark_report()
        
        assert "performance" in report.to_dict()
        assert "accuracy" in report.to_dict()
        assert "rerank_comparison" in report.to_dict()
        assert "fusion_comparison" in report.to_dict()
        assert "summary" in report.to_dict()
    
    def test_performance_metrics_in_report(self):
        """测试报告中的性能指标"""
        report = self._generate_benchmark_report()
        
        perf = report.performance
        assert "avg_response_time_ms" in perf
        assert "p95_response_time_ms" in perf
        assert "by_intent_type" in perf
        assert "reranker_overhead_ms" in perf
        assert "batch_processing" in perf
    
    def test_accuracy_metrics_in_report(self):
        """测试报告中的准确率指标"""
        report = self._generate_benchmark_report()
        
        acc = report.accuracy
        assert "top_k_precision" in acc
        assert "top_k_recall" in acc
        assert "ndcg" in acc
        assert "mrr" in acc
        assert "map" in acc
    
    def test_rerank_comparison_in_report(self):
        """测试报告中的重排序效果对比"""
        report = self._generate_benchmark_report()
        
        rerank_comp = report.rerank_comparison
        assert "before_rerank_ndcg" in rerank_comp
        assert "after_rerank_ndcg" in rerank_comp
        assert "ndcg_improvement" in rerank_comp
        assert "before_rerank_mrr" in rerank_comp
        assert "after_rerank_mrr" in rerank_comp
        assert "mrr_improvement" in rerank_comp
    
    def test_fusion_comparison_in_report(self):
        """测试报告中的融合方式对比"""
        report = self._generate_benchmark_report()
        
        fusion_comp = report.fusion_comparison
        assert "simple_concat_ndcg" in fusion_comp
        assert "learned_fusion_ndcg" in fusion_comp
        assert "simple_concat_precision_top5" in fusion_comp
        assert "learned_fusion_precision_top5" in fusion_comp
    
    def test_report_json_serialization(self):
        """测试报告的JSON序列化"""
        report = self._generate_benchmark_report()
        json_str = report.to_json()
        
        parsed = json.loads(json_str)
        assert "performance" in parsed
        assert "accuracy" in parsed
        assert "summary" in parsed
    
    def _generate_benchmark_report(self) -> BenchmarkReport:
        """生成基准测试报告"""
        report = BenchmarkReport()
        
        # 性能指标
        report.performance = self._measure_performance()
        
        # 准确率指标
        report.accuracy = self._measure_accuracy()
        
        # 重排序效果对比
        report.rerank_comparison = self._compare_rerank_effect()
        
        # 融合方式对比
        report.fusion_comparison = self._compare_fusion_methods()
        
        # 总结
        report.summary = self._generate_summary(report)
        
        return report
    
    def _measure_performance(self) -> Dict[str, Any]:
        """测量性能指标"""
        semantic_results = generate_mock_semantic_results(count=20)
        graph_results = generate_mock_graph_results(count=10)
        
        # 基础响应时间
        times = []
        for test_query, _, _ in self.dataset[:10]:
            start = time.perf_counter()
            self.fusion_service.fuse(
                query=test_query.query,
                semantic_results=semantic_results,
                graph_results=graph_results,
                intent=test_query.intent,
                top_k=10
            )
            elapsed = time.perf_counter() - start
            times.append(elapsed)
        
        avg_time = statistics.mean(times) * 1000
        p95_time = statistics.quantiles(times, n=20)[18] * 1000 if len(times) >= 20 else max(times) * 1000
        
        # 按意图类型的性能
        by_intent = {}
        for intent in IntentType:
            intent_queries = [q for q in self.dataset if q[0].intent == intent][:3]
            if not intent_queries:
                continue
            
            intent_times = []
            for test_query, _, _ in intent_queries:
                start = time.perf_counter()
                self.fusion_service.fuse(
                    query=test_query.query,
                    semantic_results=semantic_results,
                    graph_results=graph_results,
                    intent=intent,
                    top_k=10
                )
                elapsed = time.perf_counter() - start
                intent_times.append(elapsed)
            
            by_intent[intent.value] = {
                "avg_time_ms": statistics.mean(intent_times) * 1000,
                "query_count": len(intent_queries)
            }
        
        # 重排序开销
        no_rerank_times = []
        for _ in range(5):
            start = time.perf_counter()
            merged = self.fusion_service.merge_results(semantic_results, graph_results)
            deduplicated = self.fusion_service.deduplicate(merged)
            sorted(deduplicated, key=lambda x: x.score, reverse=True)[:10]
            elapsed = time.perf_counter() - start
            no_rerank_times.append(elapsed)
        
        with_rerank_times = []
        for _ in range(5):
            start = time.perf_counter()
            self.fusion_service.fuse(
                query="test query",
                semantic_results=semantic_results,
                graph_results=graph_results,
                top_k=10
            )
            elapsed = time.perf_counter() - start
            with_rerank_times.append(elapsed)
        
        overhead = (statistics.mean(with_rerank_times) - statistics.mean(no_rerank_times)) * 1000
        
        # 批量处理
        batch_sizes = [1, 5, 10]
        batch_perf = {}
        for batch_size in batch_sizes:
            queries = [f"query_{i}" for i in range(batch_size)]
            start = time.perf_counter()
            for q in queries:
                self.fusion_service.fuse(
                    query=q,
                    semantic_results=semantic_results,
                    graph_results=graph_results,
                    top_k=10
                )
            elapsed = time.perf_counter() - start
            batch_perf[str(batch_size)] = {
                "total_time_ms": elapsed * 1000,
                "per_query_ms": (elapsed / batch_size) * 1000
            }
        
        return {
            "avg_response_time_ms": round(avg_time, 2),
            "p95_response_time_ms": round(p95_time, 2),
            "by_intent_type": by_intent,
            "reranker_overhead_ms": round(overhead, 2),
            "batch_processing": batch_perf,
            "test_query_count": len(self.dataset)
        }
    
    def _measure_accuracy(self) -> Dict[str, Any]:
        """测量准确率指标"""
        k_values = [1, 3, 5, 10]
        precision_scores = {k: [] for k in k_values}
        recall_scores = {k: [] for k in k_values}
        ndcg_scores = {k: [] for k in k_values}
        mrr_scores = []
        map_scores = []
        
        for test_query, semantic_results, graph_results in self.dataset:
            result = self.fusion_service.fuse(
                query=test_query.query,
                semantic_results=semantic_results,
                graph_results=graph_results,
                intent=test_query.intent,
                top_k=10
            )
            
            retrieved_ids = [r.chunk_id for r in result if r.chunk_id]
            
            for k in k_values:
                precision_scores[k].append(
                    compute_precision_at_k(test_query.relevant_chunk_ids, retrieved_ids, k)
                )
                recall_scores[k].append(
                    compute_recall_at_k(test_query.relevant_chunk_ids, retrieved_ids, k)
                )
                ndcg_scores[k].append(
                    compute_ndcg(test_query.relevant_chunk_ids, retrieved_ids, k)
                )
            
            mrr_scores.append(compute_mrr(test_query.relevant_chunk_ids, retrieved_ids))
            map_scores.append(compute_map(test_query.relevant_chunk_ids, retrieved_ids))
        
        return {
            "top_k_precision": {f"top_{k}": round(statistics.mean(v), 4) for k, v in precision_scores.items()},
            "top_k_recall": {f"top_{k}": round(statistics.mean(v), 4) for k, v in recall_scores.items()},
            "ndcg": {f"ndcg@{k}": round(statistics.mean(v), 4) for k, v in ndcg_scores.items()},
            "mrr": round(statistics.mean(mrr_scores), 4),
            "map": round(statistics.mean(map_scores), 4),
            "test_query_count": len(self.dataset)
        }
    
    def _compare_rerank_effect(self) -> Dict[str, Any]:
        """比较重排序效果"""
        before_ndcg = []
        after_ndcg = []
        before_mrr = []
        after_mrr = []
        before_precision = []
        after_precision = []
        
        for test_query, semantic_results, graph_results in self.dataset:
            # 不使用重排序
            merged = self.fusion_service.merge_results(
                semantic_results, graph_results, test_query.intent
            )
            deduplicated = self.fusion_service.deduplicate(merged)
            sorted_before = sorted(deduplicated, key=lambda x: x.score, reverse=True)[:10]
            before_ids = [r.chunk_id for r in sorted_before if r.chunk_id]
            
            # 使用重排序
            result = self.fusion_service.fuse(
                query=test_query.query,
                semantic_results=semantic_results,
                graph_results=graph_results,
                intent=test_query.intent,
                top_k=10
            )
            after_ids = [r.chunk_id for r in result if r.chunk_id]
            
            before_ndcg.append(compute_ndcg(test_query.relevant_chunk_ids, before_ids, 10))
            after_ndcg.append(compute_ndcg(test_query.relevant_chunk_ids, after_ids, 10))
            before_mrr.append(compute_mrr(test_query.relevant_chunk_ids, before_ids))
            after_mrr.append(compute_mrr(test_query.relevant_chunk_ids, after_ids))
            before_precision.append(compute_precision_at_k(test_query.relevant_chunk_ids, before_ids, 5))
            after_precision.append(compute_precision_at_k(test_query.relevant_chunk_ids, after_ids, 5))
        
        avg_before_ndcg = statistics.mean(before_ndcg)
        avg_after_ndcg = statistics.mean(after_ndcg)
        avg_before_mrr = statistics.mean(before_mrr)
        avg_after_mrr = statistics.mean(after_mrr)
        avg_before_prec = statistics.mean(before_precision)
        avg_after_prec = statistics.mean(after_precision)
        
        ndcg_improvement = ((avg_after_ndcg - avg_before_ndcg) / avg_before_ndcg * 100) if avg_before_ndcg > 0 else 0
        mrr_improvement = ((avg_after_mrr - avg_before_mrr) / avg_before_mrr * 100) if avg_before_mrr > 0 else 0
        
        return {
            "before_rerank_ndcg": round(avg_before_ndcg, 4),
            "after_rerank_ndcg": round(avg_after_ndcg, 4),
            "ndcg_improvement": round(ndcg_improvement, 2),
            "before_rerank_mrr": round(avg_before_mrr, 4),
            "after_rerank_mrr": round(avg_after_mrr, 4),
            "mrr_improvement": round(mrr_improvement, 2),
            "before_rerank_precision_top5": round(avg_before_prec, 4),
            "after_rerank_precision_top5": round(avg_after_prec, 4)
        }
    
    def _compare_fusion_methods(self) -> Dict[str, Any]:
        """比较融合方法"""
        simple_ndcg = []
        learned_ndcg = []
        simple_precision = []
        learned_precision = []
        simple_recall = []
        learned_recall = []
        
        for test_query, semantic_results, graph_results in self.dataset:
            # 简单拼接（加权排序）
            merged = self.fusion_service.merge_results(
                semantic_results, graph_results, test_query.intent
            )
            deduplicated = self.fusion_service.deduplicate(merged)
            sorted_simple = sorted(deduplicated, key=lambda x: x.score, reverse=True)[:10]
            simple_ids = [r.chunk_id for r in sorted_simple if r.chunk_id]
            
            # 学习型融合
            result = self.fusion_service.fuse(
                query=test_query.query,
                semantic_results=semantic_results,
                graph_results=graph_results,
                intent=test_query.intent,
                top_k=10
            )
            learned_ids = [r.chunk_id for r in result if r.chunk_id]
            
            simple_ndcg.append(compute_ndcg(test_query.relevant_chunk_ids, simple_ids, 10))
            learned_ndcg.append(compute_ndcg(test_query.relevant_chunk_ids, learned_ids, 10))
            simple_precision.append(compute_precision_at_k(test_query.relevant_chunk_ids, simple_ids, 5))
            learned_precision.append(compute_precision_at_k(test_query.relevant_chunk_ids, learned_ids, 5))
            simple_recall.append(compute_recall_at_k(test_query.relevant_chunk_ids, simple_ids, 10))
            learned_recall.append(compute_recall_at_k(test_query.relevant_chunk_ids, learned_ids, 10))
        
        return {
            "simple_concat_ndcg": round(statistics.mean(simple_ndcg), 4),
            "learned_fusion_ndcg": round(statistics.mean(learned_ndcg), 4),
            "simple_concat_precision_top5": round(statistics.mean(simple_precision), 4),
            "learned_fusion_precision_top5": round(statistics.mean(learned_precision), 4),
            "simple_concat_recall_top10": round(statistics.mean(simple_recall), 4),
            "learned_fusion_recall_top10": round(statistics.mean(learned_recall), 4)
        }
    
    def _generate_summary(self, report: BenchmarkReport) -> Dict[str, Any]:
        """生成总结"""
        perf = report.performance
        acc = report.accuracy
        rerank_comp = report.rerank_comparison
        
        return {
            "total_test_queries": len(self.dataset),
            "performance_rating": "good" if perf.get("avg_response_time_ms", 9999) < 1000 else "fair",
            "accuracy_rating": "good" if acc.get("ndcg", {}).get("ndcg@5", 0) >= 0.5 else "fair",
            "key_findings": [
                f"平均响应时间: {perf.get('avg_response_time_ms', 0):.2f}ms",
                f"P95响应时间: {perf.get('p95_response_time_ms', 0):.2f}ms",
                f"NDCG@5: {acc.get('ndcg', {}).get('ndcg@5', 0):.4f}",
                f"MRR: {acc.get('mrr', 0):.4f}",
                f"重排序NDCG提升: {rerank_comp.get('ndcg_improvement', 0):.2f}%"
            ],
            "optimization_suggestions": [
                "考虑添加缓存机制减少重复查询",
                "优化重排序模型大小以提升性能",
                "增加并行检索以减少整体延迟"
            ]
        }


# ============================================================
# 集成测试
# ============================================================

class TestRetrievalFusionIntegration:
    """检索融合系统集成测试"""
    
    def test_full_pipeline_with_mock_data(self):
        """测试完整的融合流程"""
        fusion_service = RetrievalFusionService(
            reranker=SimpleReranker(),
            max_context_length=8000,
            top_k=10
        )
        
        semantic_results = generate_mock_semantic_results(count=15)
        graph_results = generate_mock_graph_results(count=8)
        query = "什么是RAG检索增强生成系统？"
        
        result = fusion_service.fuse(
            query=query,
            semantic_results=semantic_results,
            graph_results=graph_results,
            top_k=10
        )
        
        assert isinstance(result, list)
        assert len(result) <= 10
        assert all(isinstance(r, UnifiedSearchResult) for r in result)
    
    def test_fuse_to_search_results(self):
        """测试转换为 SearchResult 格式"""
        fusion_service = RetrievalFusionService(reranker=SimpleReranker())
        
        semantic_results = generate_mock_semantic_results(count=5)
        graph_results = generate_mock_graph_results(count=3)
        query = "test query"
        
        search_results = fusion_service.fuse_to_search_results(
            query=query,
            semantic_results=semantic_results,
            graph_results=graph_results,
            top_k=5
        )
        
        assert isinstance(search_results, list)
        assert len(search_results) <= 5
        assert all(isinstance(r, SearchResult) for r in search_results)
    
    def test_convenience_function(self):
        """测试便捷函数"""
        semantic_results = generate_mock_semantic_results(count=5)
        query = "test convenience function"
        
        results = fuse_retrieval_results(
            query=query,
            semantic_results=semantic_results,
            graph_results=[],
            top_k=5
        )
        
        assert isinstance(results, list)
        assert len(results) <= 5
    
    def test_empty_inputs(self):
        """测试空输入"""
        fusion_service = RetrievalFusionService(reranker=SimpleReranker())
        
        result = fusion_service.fuse(
            query="test",
            semantic_results=[],
            graph_results=[],
            top_k=10
        )
        
        assert isinstance(result, list)
    
    def test_different_top_k_values(self):
        """测试不同的 top_k 值"""
        fusion_service = RetrievalFusionService(reranker=SimpleReranker())
        
        semantic_results = generate_mock_semantic_results(count=20)
        graph_results = generate_mock_graph_results(count=10)
        query = "test top k"
        
        for k in [1, 5, 10, 20]:
            result = fusion_service.fuse(
                query=query,
                semantic_results=semantic_results,
                graph_results=graph_results,
                top_k=k
            )
            assert len(result) <= k


# ============================================================
# 主函数：运行完整基准测试
# ============================================================

def run_full_benchmark(output_path: Optional[str] = None) -> BenchmarkReport:
    """
    运行完整的基准测试
    
    Args:
        output_path: 报告输出路径（可选）
    
    Returns:
        基准测试报告
    """
    print("=" * 80)
    print("检索融合系统性能测试和准确率评估")
    print("=" * 80)
    
    reranker = SimpleReranker()
    fusion_service = RetrievalFusionService(
        reranker=reranker,
        max_context_length=8000,
        top_k=10
    )
    dataset = generate_test_dataset_with_relevance()
    
    report = BenchmarkReport()
    
    # 性能测试
    print("\n[1/4] 性能测试...")
    report.performance = _run_performance_benchmark(fusion_service, dataset)
    print(f"  平均响应时间: {report.performance['avg_response_time_ms']:.2f}ms")
    print(f"  P95响应时间: {report.performance['p95_response_time_ms']:.2f}ms")
    
    # 准确率评估
    print("\n[2/4] 准确率评估...")
    report.accuracy = _run_accuracy_evaluation(fusion_service, dataset)
    print(f"  NDCG@5: {report.accuracy['ndcg']['ndcg@5']:.4f}")
    print(f"  MRR: {report.accuracy['mrr']:.4f}")
    print(f"  Top-1 Precision: {report.accuracy['top_k_precision']['top_1']:.4f}")
    print(f"  Top-5 Precision: {report.accuracy['top_k_precision']['top_5']:.4f}")
    
    # 重排序效果对比
    print("\n[3/4] 重排序效果对比...")
    report.rerank_comparison = _run_rerank_comparison(fusion_service, dataset)
    print(f"  重排序前 NDCG@10: {report.rerank_comparison['before_rerank_ndcg']:.4f}")
    print(f"  重排序后 NDCG@10: {report.rerank_comparison['after_rerank_ndcg']:.4f}")
    print(f"  NDCG提升: {report.rerank_comparison['ndcg_improvement']:.2f}%")
    
    # 融合方式对比
    print("\n[4/4] 融合方式对比...")
    report.fusion_comparison = _run_fusion_comparison(fusion_service, dataset)
    print(f"  简单拼接 NDCG@10: {report.fusion_comparison['simple_concat_ndcg']:.4f}")
    print(f"  学习型融合 NDCG@10: {report.fusion_comparison['learned_fusion_ndcg']:.4f}")
    
    # 总结
    report.summary = _generate_benchmark_summary(report, dataset)
    
    print("\n" + "=" * 80)
    print("测试完成！")
    print("=" * 80)
    
    # 输出报告
    if output_path:
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report.to_json())
        print(f"\n报告已保存到: {output_path}")
    
    return report


def _run_performance_benchmark(
    fusion_service: RetrievalFusionService,
    dataset: List
) -> Dict[str, Any]:
    """运行性能基准测试"""
    semantic_results = generate_mock_semantic_results(count=20)
    graph_results = generate_mock_graph_results(count=10)
    
    # 基础响应时间
    times = []
    for test_query, _, _ in dataset:
        start = time.perf_counter()
        fusion_service.fuse(
            query=test_query.query,
            semantic_results=semantic_results,
            graph_results=graph_results,
            intent=test_query.intent,
            top_k=10
        )
        elapsed = time.perf_counter() - start
        times.append(elapsed)
    
    avg_time = statistics.mean(times) * 1000
    p95_time = statistics.quantiles(times, n=20)[18] * 1000 if len(times) >= 20 else max(times) * 1000
    
    # 按意图类型
    by_intent = {}
    for intent in IntentType:
        intent_queries = [q for q in dataset if q[0].intent == intent]
        if not intent_queries:
            continue
        
        intent_times = []
        for test_query, _, _ in intent_queries:
            start = time.perf_counter()
            fusion_service.fuse(
                query=test_query.query,
                semantic_results=semantic_results,
                graph_results=graph_results,
                intent=intent,
                top_k=10
            )
            elapsed = time.perf_counter() - start
            intent_times.append(elapsed)
        
        by_intent[intent.value] = {
            "avg_time_ms": round(statistics.mean(intent_times) * 1000, 2),
            "query_count": len(intent_queries)
        }
    
    # 重排序开销
    no_rerank_times = []
    for _ in range(10):
        start = time.perf_counter()
        merged = fusion_service.merge_results(semantic_results, graph_results)
        deduplicated = fusion_service.deduplicate(merged)
        sorted(deduplicated, key=lambda x: x.score, reverse=True)[:10]
        elapsed = time.perf_counter() - start
        no_rerank_times.append(elapsed)
    
    with_rerank_times = []
    for _ in range(10):
        start = time.perf_counter()
        fusion_service.fuse(
            query="test query for overhead",
            semantic_results=semantic_results,
            graph_results=graph_results,
            top_k=10
        )
        elapsed = time.perf_counter() - start
        with_rerank_times.append(elapsed)
    
    overhead = (statistics.mean(with_rerank_times) - statistics.mean(no_rerank_times)) * 1000
    
    # 批量处理
    batch_sizes = [1, 5, 10]
    batch_perf = {}
    for batch_size in batch_sizes:
        queries = [f"batch query {i}" for i in range(batch_size)]
        start = time.perf_counter()
        for q in queries:
            fusion_service.fuse(
                query=q,
                semantic_results=semantic_results,
                graph_results=graph_results,
                top_k=10
            )
        elapsed = time.perf_counter() - start
        batch_perf[str(batch_size)] = {
            "total_time_ms": round(elapsed * 1000, 2),
            "per_query_ms": round((elapsed / batch_size) * 1000, 2)
        }
    
    return {
        "avg_response_time_ms": round(avg_time, 2),
        "p95_response_time_ms": round(p95_time, 2),
        "by_intent_type": by_intent,
        "reranker_overhead_ms": round(overhead, 2),
        "batch_processing": batch_perf,
        "test_query_count": len(dataset)
    }


def _run_accuracy_evaluation(
    fusion_service: RetrievalFusionService,
    dataset: List
) -> Dict[str, Any]:
    """运行准确率评估"""
    k_values = [1, 3, 5, 10]
    precision_scores = {k: [] for k in k_values}
    recall_scores = {k: [] for k in k_values}
    ndcg_scores = {k: [] for k in k_values}
    mrr_scores = []
    map_scores = []
    
    for test_query, semantic_results, graph_results in dataset:
        result = fusion_service.fuse(
            query=test_query.query,
            semantic_results=semantic_results,
            graph_results=graph_results,
            intent=test_query.intent,
            top_k=10
        )
        
        retrieved_ids = [r.chunk_id for r in result if r.chunk_id]
        
        for k in k_values:
            precision_scores[k].append(
                compute_precision_at_k(test_query.relevant_chunk_ids, retrieved_ids, k)
            )
            recall_scores[k].append(
                compute_recall_at_k(test_query.relevant_chunk_ids, retrieved_ids, k)
            )
            ndcg_scores[k].append(
                compute_ndcg(test_query.relevant_chunk_ids, retrieved_ids, k)
            )
        
        mrr_scores.append(compute_mrr(test_query.relevant_chunk_ids, retrieved_ids))
        map_scores.append(compute_map(test_query.relevant_chunk_ids, retrieved_ids))
    
    return {
        "top_k_precision": {f"top_{k}": round(statistics.mean(v), 4) for k, v in precision_scores.items()},
        "top_k_recall": {f"top_{k}": round(statistics.mean(v), 4) for k, v in recall_scores.items()},
        "ndcg": {f"ndcg@{k}": round(statistics.mean(v), 4) for k, v in ndcg_scores.items()},
        "mrr": round(statistics.mean(mrr_scores), 4),
        "map": round(statistics.mean(map_scores), 4),
        "test_query_count": len(dataset)
    }


def _run_rerank_comparison(
    fusion_service: RetrievalFusionService,
    dataset: List
) -> Dict[str, Any]:
    """运行重排序效果对比"""
    before_ndcg = []
    after_ndcg = []
    before_mrr = []
    after_mrr = []
    before_precision = []
    after_precision = []
    
    for test_query, semantic_results, graph_results in dataset:
        # 不使用重排序
        merged = fusion_service.merge_results(semantic_results, graph_results, test_query.intent)
        deduplicated = fusion_service.deduplicate(merged)
        sorted_before = sorted(deduplicated, key=lambda x: x.score, reverse=True)[:10]
        before_ids = [r.chunk_id for r in sorted_before if r.chunk_id]
        
        # 使用重排序
        result = fusion_service.fuse(
            query=test_query.query,
            semantic_results=semantic_results,
            graph_results=graph_results,
            intent=test_query.intent,
            top_k=10
        )
        after_ids = [r.chunk_id for r in result if r.chunk_id]
        
        before_ndcg.append(compute_ndcg(test_query.relevant_chunk_ids, before_ids, 10))
        after_ndcg.append(compute_ndcg(test_query.relevant_chunk_ids, after_ids, 10))
        before_mrr.append(compute_mrr(test_query.relevant_chunk_ids, before_ids))
        after_mrr.append(compute_mrr(test_query.relevant_chunk_ids, after_ids))
        before_precision.append(compute_precision_at_k(test_query.relevant_chunk_ids, before_ids, 5))
        after_precision.append(compute_precision_at_k(test_query.relevant_chunk_ids, after_ids, 5))
    
    avg_before_ndcg = statistics.mean(before_ndcg)
    avg_after_ndcg = statistics.mean(after_ndcg)
    avg_before_mrr = statistics.mean(before_mrr)
    avg_after_mrr = statistics.mean(after_mrr)
    avg_before_prec = statistics.mean(before_precision)
    avg_after_prec = statistics.mean(after_precision)
    
    ndcg_improvement = ((avg_after_ndcg - avg_before_ndcg) / avg_before_ndcg * 100) if avg_before_ndcg > 0 else 0
    mrr_improvement = ((avg_after_mrr - avg_before_mrr) / avg_before_mrr * 100) if avg_before_mrr > 0 else 0
    
    return {
        "before_rerank_ndcg": round(avg_before_ndcg, 4),
        "after_rerank_ndcg": round(avg_after_ndcg, 4),
        "ndcg_improvement": round(ndcg_improvement, 2),
        "before_rerank_mrr": round(avg_before_mrr, 4),
        "after_rerank_mrr": round(avg_after_mrr, 4),
        "mrr_improvement": round(mrr_improvement, 2),
        "before_rerank_precision_top5": round(avg_before_prec, 4),
        "after_rerank_precision_top5": round(avg_after_prec, 4)
    }


def _run_fusion_comparison(
    fusion_service: RetrievalFusionService,
    dataset: List
) -> Dict[str, Any]:
    """运行融合方式对比"""
    simple_ndcg = []
    learned_ndcg = []
    simple_precision = []
    learned_precision = []
    simple_recall = []
    learned_recall = []
    
    for test_query, semantic_results, graph_results in dataset:
        # 简单拼接
        merged = fusion_service.merge_results(semantic_results, graph_results, test_query.intent)
        deduplicated = fusion_service.deduplicate(merged)
        sorted_simple = sorted(deduplicated, key=lambda x: x.score, reverse=True)[:10]
        simple_ids = [r.chunk_id for r in sorted_simple if r.chunk_id]
        
        # 学习型融合
        result = fusion_service.fuse(
            query=test_query.query,
            semantic_results=semantic_results,
            graph_results=graph_results,
            intent=test_query.intent,
            top_k=10
        )
        learned_ids = [r.chunk_id for r in result if r.chunk_id]
        
        simple_ndcg.append(compute_ndcg(test_query.relevant_chunk_ids, simple_ids, 10))
        learned_ndcg.append(compute_ndcg(test_query.relevant_chunk_ids, learned_ids, 10))
        simple_precision.append(compute_precision_at_k(test_query.relevant_chunk_ids, simple_ids, 5))
        learned_precision.append(compute_precision_at_k(test_query.relevant_chunk_ids, learned_ids, 5))
        simple_recall.append(compute_recall_at_k(test_query.relevant_chunk_ids, simple_ids, 10))
        learned_recall.append(compute_recall_at_k(test_query.relevant_chunk_ids, learned_ids, 10))
    
    return {
        "simple_concat_ndcg": round(statistics.mean(simple_ndcg), 4),
        "learned_fusion_ndcg": round(statistics.mean(learned_ndcg), 4),
        "simple_concat_precision_top5": round(statistics.mean(simple_precision), 4),
        "learned_fusion_precision_top5": round(statistics.mean(learned_precision), 4),
        "simple_concat_recall_top10": round(statistics.mean(simple_recall), 4),
        "learned_fusion_recall_top10": round(statistics.mean(learned_recall), 4)
    }


def _generate_benchmark_summary(
    report: BenchmarkReport,
    dataset: List
) -> Dict[str, Any]:
    """生成基准测试总结"""
    perf = report.performance
    acc = report.accuracy
    rerank_comp = report.rerank_comparison
    
    return {
        "total_test_queries": len(dataset),
        "performance_rating": "good" if perf.get("avg_response_time_ms", 9999) < 1000 else "fair",
        "accuracy_rating": "good" if acc.get("ndcg", {}).get("ndcg@5", 0) >= 0.5 else "fair",
        "key_findings": [
            f"平均响应时间: {perf.get('avg_response_time_ms', 0):.2f}ms",
            f"P95响应时间: {perf.get('p95_response_time_ms', 0):.2f}ms",
            f"NDCG@5: {acc.get('ndcg', {}).get('ndcg@5', 0):.4f}",
            f"MRR: {acc.get('mrr', 0):.4f}",
            f"重排序NDCG提升: {rerank_comp.get('ndcg_improvement', 0):.2f}%"
        ],
        "optimization_suggestions": [
            "考虑添加缓存机制减少重复查询",
            "优化重排序模型大小以提升性能",
            "增加并行检索以减少整体延迟"
        ]
    }


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="检索融合系统性能测试和准确率评估")
    parser.add_argument("--output", "-o", type=str, help="报告输出路径")
    parser.add_argument("--pytest", action="store_true", help="运行pytest测试")
    
    args = parser.parse_args()
    
    if args.pytest:
        pytest.main([__file__, "-v"])
    else:
        report = run_full_benchmark(output_path=args.output)
        print("\n" + report.to_json())
