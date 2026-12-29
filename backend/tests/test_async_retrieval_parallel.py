"""
性能测试 - 异步检索并行化

验证异步并行检索的性能提升：
- 串行检索 vs 并行检索的性能对比
- 超时保护功能验证
- 错误降级功能验证
- 流式输出支持

Requirements: 13.3
"""

import sys
import os
import time
import statistics
import asyncio
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import Mock, MagicMock, patch, AsyncMock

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

_ensure_package_stub("config")
_ensure_package_stub("services")
_ensure_package_stub("services.qa")
_ensure_package_stub("services.search")
_ensure_package_stub("services.embedding")
_ensure_package_stub("services.vector")
_ensure_package_stub("models")

_settings_path = os.path.join(_backend_dir, "config", "settings.py")
_load_module_directly("config.settings", _settings_path)

_chunk_filters_path = os.path.join(_backend_dir, "services", "search", "chunk_filters.py")
_load_module_directly("services.search.chunk_filters", _chunk_filters_path)

_reranker_loader_path = os.path.join(_backend_dir, "services", "search", "reranker_loader.py")
_load_module_directly("services.search.reranker_loader", _reranker_loader_path)

_vector_store_path = os.path.join(_backend_dir, "services", "vector", "vector_store.py")
_load_module_directly("services.vector.vector_store", _vector_store_path)

_embedding_service_path = os.path.join(_backend_dir, "services", "embedding", "embedding_service.py")
_load_module_directly("services.embedding.embedding_service", _embedding_service_path)

_image_embedding_path = os.path.join(_backend_dir, "services", "embedding", "image_embedding_service.py")
_load_module_directly("services.embedding.image_embedding_service", _image_embedding_path)

_vector_cache_path = os.path.join(_backend_dir, "services", "qa", "vector_cache.py")
_load_module_directly("services.qa.vector_cache", _vector_cache_path)

_search_path = os.path.join(_backend_dir, "services", "search", "search_service.py")
_search_module = _load_module_directly("services.search.search_service", _search_path)

_intent_path = os.path.join(_backend_dir, "services", "qa", "intent_classifier.py")
_intent_module = _load_module_directly("services.qa.intent_classifier", _intent_path)

_reranker_path = os.path.join(_backend_dir, "services", "qa", "reranker.py")
_reranker_module = _load_module_directly("services.qa.reranker", _reranker_path)

_retrieval_path = os.path.join(_backend_dir, "services", "qa", "retrieval.py")
_retrieval_module = _load_module_directly("services.qa.retrieval", _retrieval_path)

RetrievalFusionService = _retrieval_module.RetrievalFusionService
UnifiedSearchResult = _retrieval_module.UnifiedSearchResult
QueryType = _retrieval_module.QueryType
get_retrieval_fusion_service = _retrieval_module.get_retrieval_fusion_service
fuse_retrieval_results = _retrieval_module.fuse_retrieval_results
async_fuse_retrieval_parallel = _retrieval_module.async_fuse_retrieval_parallel

SimpleReranker = _reranker_module.SimpleReranker
RerankerInterface = _reranker_module.RerankerInterface
RerankResult = _reranker_module.RerankResult

IntentType = _intent_module.IntentType
classify_intent = _intent_module.classify_intent

SearchResult = _search_module.SearchResult


def generate_mock_semantic_results(count: int = 10, base_score: float = 0.8) -> List[SearchResult]:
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


def generate_mock_graph_results(count: int = 5) -> List[UnifiedSearchResult]:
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


async def slow_semantic_retrieval(delay: float = 0.5, count: int = 10) -> List[SearchResult]:
    """模拟慢速语义检索"""
    await asyncio.sleep(delay)
    return generate_mock_semantic_results(count=count)


async def slow_graph_retrieval(delay: float = 0.3, count: int = 5) -> List[UnifiedSearchResult]:
    """生成慢速图检索"""
    await asyncio.sleep(delay)
    return generate_mock_graph_results(count=count)


async def failing_semantic_retrieval() -> List[SearchResult]:
    """模拟失败的语义检索"""
    raise RuntimeError("Semantic retrieval failed")


async def failing_graph_retrieval() -> List[UnifiedSearchResult]:
    """模拟失败的图检索"""
    raise RuntimeError("Graph retrieval failed")


async def slow_enrichment(results: List[SearchResult], delay: float = 0.2) -> List[SearchResult]:
    """模拟慢速结果丰富化"""
    await asyncio.sleep(delay)
    return results


class TestAsyncRetrievalParallel:
    """异步并行检索性能测试"""

    def setup_method(self):
        """每个测试方法前的设置"""
        self.reranker = SimpleReranker()
        self.fusion_service = RetrievalFusionService(
            reranker=self.reranker,
            max_context_length=8000,
            top_k=10
        )

    @pytest.mark.asyncio
    async def test_parallel_retrieval_basic(self):
        """测试基础并行检索功能"""
        query = "What is RAG retrieval?"

        async def semantic_fn():
            return await slow_semantic_retrieval(delay=0.1, count=10)

        async def graph_fn():
            return await slow_graph_retrieval(delay=0.1, count=5)

        results, stats = await async_fuse_retrieval_parallel(
            query=query,
            semantic_retrieval_fn=semantic_fn,
            graph_retrieval_fn=graph_fn,
            top_k=10,
        )

        assert len(results) > 0
        assert stats["semantic_success"] is True
        assert stats["graph_success"] is True
        assert stats["used_parallel"] is True
        assert stats["semantic_count"] == 10
        assert stats["graph_count"] == 5

    @pytest.mark.asyncio
    async def test_parallel_vs_serial_performance(self):
        """对比并行检索和串行检索的性能"""
        query = "Performance comparison test query"
        semantic_delay = 0.2
        graph_delay = 0.15
        iterations = 5

        parallel_times = []
        serial_times = []

        for _ in range(iterations):
            start = time.perf_counter()

            async def semantic_fn():
                return await slow_semantic_retrieval(delay=semantic_delay, count=15)

            async def graph_fn():
                return await slow_graph_retrieval(delay=graph_delay, count=8)

            results, stats = await async_fuse_retrieval_parallel(
                query=query,
                semantic_retrieval_fn=semantic_fn,
                graph_retrieval_fn=graph_fn,
                top_k=10,
            )

            elapsed = time.perf_counter() - start
            parallel_times.append(elapsed)

        for _ in range(iterations):
            start = time.perf_counter()

            semantic_results = await slow_semantic_retrieval(delay=semantic_delay, count=15)
            graph_results = await slow_graph_retrieval(delay=graph_delay, count=8)

            fused = self.fusion_service.fuse(
                query=query,
                semantic_results=semantic_results,
                graph_results=graph_results,
                top_k=10,
            )

            elapsed = time.perf_counter() - start
            serial_times.append(elapsed)

        avg_parallel = statistics.mean(parallel_times)
        avg_serial = statistics.mean(serial_times)
        speedup = (avg_serial - avg_parallel) / avg_serial * 100 if avg_serial > 0 else 0

        print(f"\n性能对比:")
        print(f"  串行检索平均时间: {avg_serial*1000:.2f}ms")
        print(f"  并行检索平均时间: {avg_parallel*1000:.2f}ms")
        print(f"  加速比: {speedup:.1f}%")

        assert avg_parallel < avg_serial
        assert speedup > 20

    @pytest.mark.asyncio
    async def test_timeout_protection_semantic(self):
        """测试语义检索超时保护"""
        query = "Timeout test query"

        async def slow_semantic():
            await asyncio.sleep(2.0)
            return generate_mock_semantic_results(count=10)

        async def fast_graph():
            return await slow_graph_retrieval(delay=0.05, count=5)

        results, stats = await async_fuse_retrieval_parallel(
            query=query,
            semantic_retrieval_fn=slow_semantic,
            graph_retrieval_fn=fast_graph,
            top_k=10,
            timeout=0.5,
        )

        assert stats["semantic_success"] is False
        assert stats["graph_success"] is True
        assert len(results) > 0

    @pytest.mark.asyncio
    async def test_timeout_protection_graph(self):
        """测试图检索超时保护"""
        query = "Timeout test query"

        async def fast_semantic():
            return await slow_semantic_retrieval(delay=0.05, count=10)

        async def slow_graph():
            await asyncio.sleep(2.0)
            return generate_mock_graph_results(count=5)

        results, stats = await async_fuse_retrieval_parallel(
            query=query,
            semantic_retrieval_fn=fast_semantic,
            graph_retrieval_fn=slow_graph,
            top_k=10,
            timeout=0.5,
        )

        assert stats["semantic_success"] is True
        assert stats["graph_success"] is False
        assert len(results) > 0

    @pytest.mark.asyncio
    async def test_error_degradation_semantic_fails(self):
        """测试语义检索失败时的降级"""
        query = "Error degradation test"

        async def failing_semantic():
            raise RuntimeError("Semantic retrieval failed")

        async def working_graph():
            return generate_mock_graph_results(count=5)

        results, stats = await async_fuse_retrieval_parallel(
            query=query,
            semantic_retrieval_fn=failing_semantic,
            graph_retrieval_fn=working_graph,
            top_k=10,
        )

        assert stats["semantic_success"] is False
        assert stats["graph_success"] is True
        assert len(results) > 0

    @pytest.mark.asyncio
    async def test_error_degradation_graph_fails(self):
        """测试图检索失败时的降级"""
        query = "Error degradation test"

        async def working_semantic():
            return generate_mock_semantic_results(count=10)

        async def failing_graph():
            raise RuntimeError("Graph retrieval failed")

        results, stats = await async_fuse_retrieval_parallel(
            query=query,
            semantic_retrieval_fn=working_semantic,
            graph_retrieval_fn=failing_graph,
            top_k=10,
        )

        assert stats["semantic_success"] is True
        assert stats["graph_success"] is False
        assert len(results) > 0

    @pytest.mark.asyncio
    async def test_both_retrievals_fail(self):
        """测试两个检索都失败时返回空结果"""
        query = "Both fail test"

        async def failing_semantic():
            raise RuntimeError("Semantic retrieval failed")

        async def failing_graph():
            raise RuntimeError("Graph retrieval failed")

        results, stats = await async_fuse_retrieval_parallel(
            query=query,
            semantic_retrieval_fn=failing_semantic,
            graph_retrieval_fn=failing_graph,
            top_k=10,
        )

        assert stats["semantic_success"] is False
        assert stats["graph_success"] is False
        assert len(results) == 0

    @pytest.mark.asyncio
    async def test_no_graph_retrieval(self):
        """测试仅使用语义检索（无图检索）"""
        query = "Semantic only test"

        async def semantic_fn():
            return generate_mock_semantic_results(count=10)

        results, stats = await async_fuse_retrieval_parallel(
            query=query,
            semantic_retrieval_fn=semantic_fn,
            graph_retrieval_fn=None,
            top_k=10,
        )

        assert len(results) > 0
        assert stats["semantic_success"] is True
        assert stats["graph_success"] is False

    @pytest.mark.asyncio
    async def test_parallel_with_enrichment(self):
        """测试并行检索与结果丰富化"""
        query = "Enrichment test query"

        async def semantic_fn():
            return generate_mock_semantic_results(count=10)

        async def graph_fn():
            return generate_mock_graph_results(count=5)

        async def enrichment_fn(results):
            return await slow_enrichment(results, delay=0.1)

        results, stats = await async_fuse_retrieval_parallel(
            query=query,
            semantic_retrieval_fn=semantic_fn,
            graph_retrieval_fn=graph_fn,
            top_k=10,
            enable_parallel_rerank=False,
            enrichment_fn=enrichment_fn,
        )

        assert len(results) > 0
        assert stats["semantic_success"] is True
        assert stats["graph_success"] is True

    @pytest.mark.asyncio
    async def test_performance_stats_complete(self):
        """测试性能统计信息完整性"""
        query = "Stats completeness test"

        async def semantic_fn():
            return generate_mock_semantic_results(count=10)

        async def graph_fn():
            return generate_mock_graph_results(count=5)

        results, stats = await async_fuse_retrieval_parallel(
            query=query,
            semantic_retrieval_fn=semantic_fn,
            graph_retrieval_fn=graph_fn,
            top_k=10,
        )

        required_keys = [
            "semantic_time", "graph_time", "fusion_time", "total_time",
            "semantic_success", "graph_success", "semantic_count", "graph_count",
            "used_parallel"
        ]

        for key in required_keys:
            assert key in stats, f"Missing key: {key}"

        assert stats["total_time"] > 0
        assert stats["semantic_time"] >= 0
        assert stats["graph_time"] >= 0

    @pytest.mark.asyncio
    async def test_different_intent_types_parallel(self):
        """测试不同意图类型的并行检索"""
        intent_queries = {
            IntentType.DEFINITION: "什么是知识图谱检索增强生成？",
            IntentType.COMPARISON: "比较向量检索和关键词检索的区别",
            IntentType.REASONING: "为什么重排序能提高检索准确率？",
            IntentType.CITATION: "RAPTOR论文引用了哪些文献？",
            IntentType.SIMPLE_QUERY: "如何实现语义检索系统？",
        }

        for intent, query in intent_queries.items():
            async def semantic_fn():
                return generate_mock_semantic_results(count=15)

            async def graph_fn():
                return generate_mock_graph_results(count=8)

            results, stats = await async_fuse_retrieval_parallel(
                query=query,
                semantic_retrieval_fn=semantic_fn,
                graph_retrieval_fn=graph_fn,
                intent=intent,
                top_k=10,
            )

            assert len(results) > 0
            assert stats["semantic_success"] is True
            assert stats["graph_success"] is True

    @pytest.mark.asyncio
    async def test_parallel_retrieval_consistency(self):
        """测试并行检索结果的一致性（与串行结果对比）"""
        query = "Consistency test query"
        semantic_results = generate_mock_semantic_results(count=15)
        graph_results = generate_mock_graph_results(count=8)

        serial_result = self.fusion_service.fuse(
            query=query,
            semantic_results=semantic_results,
            graph_results=graph_results,
            top_k=10,
        )

        async def semantic_fn():
            return semantic_results

        async def graph_fn():
            return graph_results

        parallel_result, stats = await async_fuse_retrieval_parallel(
            query=query,
            semantic_retrieval_fn=semantic_fn,
            graph_retrieval_fn=graph_fn,
            top_k=10,
        )

        assert len(serial_result) == len(parallel_result)

    @pytest.mark.asyncio
    async def test_streaming_compatible_parallel(self):
        """测试并行检索与流式输出的兼容性"""
        query = "Streaming compatibility test"

        async def semantic_fn():
            return generate_mock_semantic_results(count=10)

        async def graph_fn():
            return generate_mock_graph_results(count=5)

        results, stats = await async_fuse_retrieval_parallel(
            query=query,
            semantic_retrieval_fn=semantic_fn,
            graph_retrieval_fn=graph_fn,
            top_k=10,
        )

        assert len(results) > 0
        assert stats["used_parallel"] is True

        context_parts = []
        for i, result in enumerate(results, 1):
            context_parts.append(f"[文档{i}] {result.content}")
        context = "\n\n".join(context_parts)

        assert len(context) > 0
        assert "文档1" in context


class TestParallelRetrievalBenchmark:
    """并行检索基准测试"""

    def setup_method(self):
        """每个测试方法前的设置"""
        self.reranker = SimpleReranker()
        self.fusion_service = RetrievalFusionService(
            reranker=self.reranker,
            max_context_length=8000,
            top_k=10
        )

    @pytest.mark.asyncio
    async def test_benchmark_varying_semantic_delay(self):
        """基准测试：不同语义检索延迟下的并行效果"""
        query = "Benchmark query with varying delays"
        graph_delay = 0.1
        delays = [0.05, 0.1, 0.2, 0.3]
        iterations = 3

        print("\n不同语义检索延迟下的性能:")
        print(f"{'延迟(ms)':<12} {'串行(ms)':<12} {'并行(ms)':<12} {'加速比(%)':<12}")

        for semantic_delay in delays:
            parallel_times = []
            serial_times = []

            for _ in range(iterations):
                start = time.perf_counter()

                async def semantic_fn(d=semantic_delay):
                    return await slow_semantic_retrieval(delay=d, count=10)

                async def graph_fn(d=graph_delay):
                    return await slow_graph_retrieval(delay=d, count=5)

                await async_fuse_retrieval_parallel(
                    query=query,
                    semantic_retrieval_fn=semantic_fn,
                    graph_retrieval_fn=graph_fn,
                    top_k=10,
                )

                elapsed = time.perf_counter() - start
                parallel_times.append(elapsed)

            for _ in range(iterations):
                start = time.perf_counter()

                sem_results = await slow_semantic_retrieval(delay=semantic_delay, count=10)
                gph_results = await slow_graph_retrieval(delay=graph_delay, count=5)
                self.fusion_service.fuse(
                    query=query,
                    semantic_results=sem_results,
                    graph_results=gph_results,
                    top_k=10,
                )

                elapsed = time.perf_counter() - start
                serial_times.append(elapsed)

            avg_parallel = statistics.mean(parallel_times) * 1000
            avg_serial = statistics.mean(serial_times) * 1000
            speedup = (avg_serial - avg_parallel) / avg_serial * 100 if avg_serial > 0 else 0

            print(f"{semantic_delay*1000:<12.0f} {avg_serial:<12.1f} {avg_parallel:<12.1f} {speedup:<12.1f}")

            assert avg_parallel < avg_serial

    @pytest.mark.asyncio
    async def test_benchmark_varying_graph_delay(self):
        """基准测试：不同图检索延迟下的并行效果"""
        query = "Benchmark query with varying graph delays"
        semantic_delay = 0.2
        delays = [0.05, 0.1, 0.15, 0.2]
        iterations = 3

        print("\n不同图检索延迟下的性能:")
        print(f"{'图延迟(ms)':<12} {'串行(ms)':<12} {'并行(ms)':<12} {'加速比(%)':<12}")

        for graph_delay in delays:
            parallel_times = []
            serial_times = []

            for _ in range(iterations):
                start = time.perf_counter()

                async def semantic_fn(d=semantic_delay):
                    return await slow_semantic_retrieval(delay=d, count=10)

                async def graph_fn(d=graph_delay):
                    return await slow_graph_retrieval(delay=d, count=5)

                await async_fuse_retrieval_parallel(
                    query=query,
                    semantic_retrieval_fn=semantic_fn,
                    graph_retrieval_fn=graph_fn,
                    top_k=10,
                )

                elapsed = time.perf_counter() - start
                parallel_times.append(elapsed)

            for _ in range(iterations):
                start = time.perf_counter()

                sem_results = await slow_semantic_retrieval(delay=semantic_delay, count=10)
                gph_results = await slow_graph_retrieval(delay=graph_delay, count=5)
                self.fusion_service.fuse(
                    query=query,
                    semantic_results=sem_results,
                    graph_results=gph_results,
                    top_k=10,
                )

                elapsed = time.perf_counter() - start
                serial_times.append(elapsed)

            avg_parallel = statistics.mean(parallel_times) * 1000
            avg_serial = statistics.mean(serial_times) * 1000
            speedup = (avg_serial - avg_parallel) / avg_serial * 100 if avg_serial > 0 else 0

            print(f"{graph_delay*1000:<12.0f} {avg_serial:<12.1f} {avg_parallel:<12.1f} {speedup:<12.1f}")

            assert avg_parallel < avg_serial


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
