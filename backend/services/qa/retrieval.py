"""
检索融合服务 - Retrieval Fusion Service

实现图检索和语义检索的统一融合逻辑，包括：
- 统一数据结构
- 学习型重排序融合（cross-encoder）
- 动态权重分配
- 基于内容的去重
- 上下文长度管理

Requirements: 5.3
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from config.settings import settings
from services.qa.reranker import CrossEncoderReranker, get_default_reranker, RerankerInterface
from services.qa.intent_classifier import IntentType, classify_intent
from services.search.search_service import SearchResult

logger = logging.getLogger(__name__)


@dataclass
class UnifiedSearchResult:
    """
    统一的检索结果结构
    
    整合图检索和语义检索结果，便于后续融合和重排序
    """
    content: str
    source_type: str
    score: float = 0.0
    rerank_score: float = 0.0
    metadata: Optional[Dict[str, Any]] = None
    original_result: Optional[Any] = None
    chunk_id: Optional[str] = None
    file_id: Optional[str] = None
    source_name: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "content": self.content,
            "source_type": self.source_type,
            "score": self.score,
            "rerank_score": self.rerank_score,
            "metadata": self.metadata,
            "chunk_id": self.chunk_id,
            "file_id": self.file_id,
            "source_name": self.source_name
        }
    
    def to_search_result(self) -> SearchResult:
        """转换为 SearchResult 格式（向后兼容）"""
        return SearchResult(
            chunk_id=self.chunk_id or f"unified_{hash(self.content) % 1000000}",
            file_id=self.file_id or "",
            content=self.content,
            score=self.rerank_score if self.rerank_score > 0 else self.score,
            metadata=None,
            file_metadata=None
        )


class QueryType:
    """查询类型枚举"""
    SEMANTIC = "semantic"
    GRAPH = "graph"
    HYBRID = "hybrid"
    GLOBAL = "global"    # 社区报告 map-reduce
    DRIFT = "drift"      # 实体 + 社区混合


def get_query_type_for_intent(intent: IntentType) -> str:
    """根据意图类型返回推荐的查询模式。

    Returns:
        "semantic", "graph", "hybrid", "global", "drift"
    """
    routing = {
        IntentType.GLOBAL: QueryType.GLOBAL,
        IntentType.DRIFT: QueryType.DRIFT,
        IntentType.CITATION: QueryType.GRAPH,
        IntentType.COMPARISON: QueryType.HYBRID,
        IntentType.REASONING: QueryType.HYBRID,
        IntentType.DEFINITION: QueryType.SEMANTIC,
        IntentType.TOOL_CALL: QueryType.HYBRID,
        IntentType.SIMPLE_QUERY: QueryType.SEMANTIC,
    }
    return routing.get(intent, QueryType.SEMANTIC)


class RetrievalFusionService:
    """
    检索融合服务
    
    实现图检索和语义检索的统一融合逻辑
    """
    
    def __init__(
        self,
        reranker: Optional[RerankerInterface] = None,
        max_context_length: int = None,
        top_k: int = None
    ):
        self._reranker = reranker
        self._max_context_length = max_context_length or getattr(settings, "QA_MAX_CONTEXT_LENGTH", 8000)
        self._top_k = top_k or settings.QA_TOP_K
        self._intent_weights: Dict[IntentType, Tuple[float, float]] = {
            IntentType.CITATION: (0.3, 0.7),
            IntentType.COMPARISON: (0.6, 0.4),
            IntentType.REASONING: (0.7, 0.3),
            IntentType.DEFINITION: (0.8, 0.2),
            IntentType.TOOL_CALL: (0.5, 0.5),
            IntentType.SIMPLE_QUERY: (0.75, 0.25),
            IntentType.GLOBAL: (0.1, 0.1),    # 全局搜索几乎不用 chunk，用社区报告
            IntentType.DRIFT: (0.5, 0.5),     # DRIFT 混合：实体+社区各半
        }
    
    @property
    def reranker(self) -> RerankerInterface:
        if self._reranker is None:
            self._reranker = get_default_reranker()
        return self._reranker
    
    def get_intent_weights(self, intent: IntentType) -> Tuple[float, float]:
        """
        根据意图类型获取语义检索和图检索的权重
        
        Returns:
            (semantic_weight, graph_weight)
        """
        return self._intent_weights.get(intent, (0.7, 0.3))
    
    def compute_weighted_score(
        self,
        result: UnifiedSearchResult,
        semantic_weight: float,
        graph_weight: float
    ) -> float:
        """
        计算加权分数
        
        Args:
            result: 统一检索结果
            semantic_weight: 语义检索权重
            graph_weight: 图检索权重
        
        Returns:
            加权分数
        """
        if result.source_type == "semantic":
            return result.score * semantic_weight
        elif result.source_type == "graph":
            return result.score * graph_weight
        return result.score
    
    def deduplicate_by_content(
        self,
        results: List[UnifiedSearchResult],
        similarity_threshold: float = 0.85
    ) -> List[UnifiedSearchResult]:
        """
        基于内容的去重逻辑
        
        使用内容的MD5哈希和相似度检测进行去重
        
        Args:
            results: 检索结果列表
            similarity_threshold: 相似度阈值（0-1）
        
        Returns:
            去重后的结果列表
        """
        if not results:
            return []
        
        seen_hashes = set()
        seen_contents = []
        deduplicated = []
        
        for result in results:
            content = (result.content or "").strip()
            
            if not content:
                continue
            
            content_hash = self._compute_content_hash(content)
            
            if content_hash in seen_hashes:
                continue
            
            is_duplicate = False
            for seen_content in seen_contents:
                similarity = self._compute_text_similarity(content, seen_content)
                if similarity >= similarity_threshold:
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                seen_hashes.add(content_hash)
                seen_contents.append(content)
                deduplicated.append(result)
        
        return deduplicated
    
    def _compute_content_hash(self, content: str) -> str:
        """计算内容的MD5哈希"""
        normalized = content.lower().replace("\n", " ").replace("  ", " ").strip()
        return hashlib.md5(normalized.encode("utf-8")).hexdigest()
    
    def _compute_text_similarity(self, text1: str, text2: str) -> float:
        """
        计算文本相似度
        
        使用Jaccard相似度计算
        
        Args:
            text1: 文本1
            text2: 文本2
        
        Returns:
            相似度分数（0-1）
        """
        tokens1 = set(text1.lower().split())
        tokens2 = set(text2.lower().split())
        
        if not tokens1 and not tokens2:
            return 1.0
        if not tokens1 or not tokens2:
            return 0.0
        
        intersection = len(tokens1 & tokens2)
        union = len(tokens1 | tokens2)
        
        return intersection / union if union > 0 else 0.0
    
    def deduplicate_by_chunk_id(
        self,
        results: List[UnifiedSearchResult]
    ) -> List[UnifiedSearchResult]:
        """
        基于chunk_id的去重逻辑
        
        Args:
            results: 检索结果列表
        
        Returns:
            去重后的结果列表
        """
        seen = set()
        deduplicated = []
        
        for result in results:
            key = result.chunk_id or result.content[:50] if result.content else ""
            if key not in seen:
                seen.add(key)
                deduplicated.append(result)
        
        return deduplicated
    
    def deduplicate(
        self,
        results: List[UnifiedSearchResult],
        by_content: bool = True,
        by_chunk_id: bool = True
    ) -> List[UnifiedSearchResult]:
        """
        综合去重
        
        Args:
            results: 检索结果列表
            by_content: 是否基于内容去重
            by_chunk_id: 是否基于chunk_id去重
        
        Returns:
            去重后的结果列表
        """
        if not results:
            return []
        
        if by_chunk_id:
            results = self.deduplicate_by_chunk_id(results)
        
        if by_content:
            results = self.deduplicate_by_content(results)
        
        return results
    
    def merge_results(
        self,
        semantic_results: List[SearchResult],
        graph_results: List[UnifiedSearchResult],
        intent: Optional[IntentType] = None
    ) -> List[UnifiedSearchResult]:
        """
        合并图检索和语义检索结果
        
        Args:
            semantic_results: 语义检索结果
            graph_results: 图检索结果
            intent: 查询意图类型
        
        Returns:
            统一的检索结果列表
        """
        unified_results: List[UnifiedSearchResult] = []
        
        semantic_weight, graph_weight = self.get_intent_weights(intent or IntentType.SIMPLE_QUERY)
        
        for result in semantic_results:
            unified = UnifiedSearchResult(
                content=result.content,
                source_type="semantic",
                score=result.score * semantic_weight,
                chunk_id=result.chunk_id,
                file_id=result.file_id,
                metadata=self._extract_metadata(result),
                original_result=result
            )
            unified_results.append(unified)
        
        for result in graph_results:
            weighted_score = result.score * graph_weight
            unified = UnifiedSearchResult(
                content=result.content,
                source_type=result.source_type,
                score=weighted_score,
                chunk_id=result.chunk_id,
                file_id=result.file_id,
                metadata=result.metadata,
                original_result=result.original_result
            )
            unified_results.append(unified)
        
        return unified_results
    
    def _extract_metadata(self, result: SearchResult) -> Optional[Dict[str, Any]]:
        """从 SearchResult 中提取元数据"""
        metadata = {}
        
        if result.metadata:
            if hasattr(result.metadata, 'to_dict'):
                metadata.update(result.metadata.to_dict())
            elif isinstance(result.metadata, dict):
                metadata.update(result.metadata)
        
        if result.file_metadata:
            if hasattr(result.file_metadata, '__dict__'):
                metadata['file_metadata'] = vars(result.file_metadata)
            elif isinstance(result.file_metadata, dict):
                metadata['file_metadata'] = result.file_metadata
        
        return metadata if metadata else None
    
    def rerank_results(
        self,
        query: str,
        candidates: List[UnifiedSearchResult],
        top_k: int = None
    ) -> List[UnifiedSearchResult]:
        """
        使用 cross-encoder 进行重排序
        
        Args:
            query: 查询文本
            candidates: 候选结果列表
            top_k: 返回数量
        
        Returns:
            重排序后的结果列表
        """
        if not candidates:
            return []
        
        k = top_k or self._top_k
        
        if len(candidates) <= k:
            return candidates
        
        try:
            rerank_results = self.reranker.rerank(query, candidates, top_k=k)
            
            for rerank_result in rerank_results:
                original_idx = rerank_result.index
                if original_idx < len(candidates):
                    candidates[original_idx].rerank_score = rerank_result.score
            
            scored_candidates = [
                (c, c.rerank_score if c.rerank_score > 0 else c.score)
                for c in candidates
            ]
            scored_candidates.sort(key=lambda x: x[1], reverse=True)
            
            return [c for c, _ in scored_candidates[:k]]
        
        except Exception as e:
            logger.warning(f"重排序失败，使用加权分数排序: {str(e)}")
            return sorted(candidates, key=lambda x: x.score, reverse=True)[:k]
    
    def truncate_to_context_limit(
        self,
        results: List[UnifiedSearchResult],
        max_length: int = None,
        preserve_order: bool = True
    ) -> Tuple[List[UnifiedSearchResult], int]:
        """
        截断结果以避免超过LLM上下文限制
        
        Args:
            results: 检索结果列表
            max_length: 最大上下文长度
            preserve_order: 是否保持原有顺序
        
        Returns:
            (截断后的结果列表, 总长度)
        """
        if not results:
            return [], 0
        
        limit = max_length or self._max_context_length
        total_length = 0
        selected: List[UnifiedSearchResult] = []
        
        for result in results:
            content_length = len(result.content)
            
            if total_length + content_length <= limit:
                selected.append(result)
                total_length += content_length
            else:
                remaining = limit - total_length
                if remaining > 0:
                    truncated_content = result.content[:remaining]
                    truncated = UnifiedSearchResult(
                        content=truncated_content + "...",
                        source_type=result.source_type,
                        score=result.score,
                        rerank_score=result.rerank_score,
                        metadata=result.metadata,
                        original_result=result.original_result,
                        chunk_id=result.chunk_id,
                        file_id=result.file_id
                    )
                    selected.append(truncated)
                    total_length += remaining
                break
        
        return selected, total_length
    
    def fuse(
        self,
        query: str,
        semantic_results: List[SearchResult],
        graph_results: List[UnifiedSearchResult] = None,
        top_k: int = None,
        max_context_length: int = None,
        intent: Optional[IntentType] = None
    ) -> List[UnifiedSearchResult]:
        """
        完整的融合流程
        
        Args:
            query: 查询文本
            semantic_results: 语义检索结果
            graph_results: 图检索结果
            top_k: 返回数量
            max_context_length: 最大上下文长度
            intent: 查询意图类型
        
        Returns:
            融合后的检索结果列表
        """
        if intent is None:
            intent = classify_intent(query)
        
        if graph_results is None:
            graph_results = []
        
        k = top_k or self._top_k
        
        merged = self.merge_results(semantic_results, graph_results, intent)
        
        deduplicated = self.deduplicate(merged)
        
        reranked = self.rerank_results(query, deduplicated, top_k=k * 2)
        
        final, total_length = self.truncate_to_context_limit(
            reranked,
            max_length=max_context_length,
            preserve_order=True
        )
        
        if len(final) > k:
            final = final[:k]
        
        logger.debug(
            f"[Retrieval Fusion] query={query[:50]} intent={intent} "
            f"semantic={len(semantic_results)} graph={len(graph_results)} "
            f"merged={len(merged)} deduplicated={len(deduplicated)} "
            f"reranked={len(reranked)} final={len(final)} total_length={total_length}"
        )
        
        return final
    
    def fuse_to_search_results(
        self,
        query: str,
        semantic_results: List[SearchResult],
        graph_results: List[UnifiedSearchResult] = None,
        top_k: int = None,
        max_context_length: int = None,
        intent: Optional[IntentType] = None
    ) -> List[SearchResult]:
        """
        融合流程，返回 SearchResult 格式（向后兼容）
        
        Args:
            query: 查询文本
            semantic_results: 语义检索结果
            graph_results: 图检索结果
            top_k: 返回数量
            max_context_length: 最大上下文长度
            intent: 查询意图类型
        
        Returns:
            融合后的 SearchResult 列表
        """
        unified = self.fuse(
            query=query,
            semantic_results=semantic_results,
            graph_results=graph_results,
            top_k=top_k,
            max_context_length=max_context_length,
            intent=intent
        )
        
        return [result.to_search_result() for result in unified]

    async def async_fuse_parallel(
        self,
        query: str,
        semantic_retrieval_fn: Callable[[], Awaitable[List[SearchResult]]],
        graph_retrieval_fn: Optional[Callable[[], Awaitable[List[UnifiedSearchResult]]]] = None,
        top_k: int = None,
        max_context_length: int = None,
        intent: Optional[IntentType] = None,
        timeout: float = 30.0,
        enable_parallel_rerank: bool = False,
        enrichment_fn: Optional[Callable[[List[SearchResult]], Awaitable[List[SearchResult]]]] = None,
    ) -> Tuple[List[UnifiedSearchResult], Dict[str, Any]]:
        """
        异步并行融合检索

        同时发起图检索和语义检索请求，等待两者都完成后进行融合。
        支持超时保护和降级策略。

        Args:
            query: 查询文本
            semantic_retrieval_fn: 语义检索异步函数
            graph_retrieval_fn: 图检索异步函数（可选）
            top_k: 返回数量
            max_context_length: 最大上下文长度
            intent: 查询意图类型
            timeout: 单个检索超时时间（秒）
            enable_parallel_rerank: 是否启用重排序与结果丰富化并行
            enrichment_fn: 结果丰富化函数（可选）

        Returns:
            (融合后的检索结果列表, 性能统计信息)
        """
        import time

        stats: Dict[str, Any] = {
            "semantic_time": 0.0,
            "graph_time": 0.0,
            "fusion_time": 0.0,
            "total_time": 0.0,
            "semantic_success": False,
            "graph_success": False,
            "semantic_count": 0,
            "graph_count": 0,
            "used_parallel": True,
        }

        total_start = time.time()

        if intent is None:
            intent = classify_intent(query)

        k = top_k or self._top_k

        semantic_results: List[SearchResult] = []
        graph_results: List[UnifiedSearchResult] = []

        if graph_retrieval_fn is None:
            semantic_start = time.time()
            try:
                semantic_results = await asyncio.wait_for(
                    semantic_retrieval_fn(), timeout=timeout
                )
                stats["semantic_success"] = True
                stats["semantic_count"] = len(semantic_results)
            except asyncio.TimeoutError:
                logger.warning(f"[Async Retrieval] 语义检索超时 ({timeout}s)")
            except Exception as e:
                logger.warning(f"[Async Retrieval] 语义检索失败: {str(e)}")
            stats["semantic_time"] = time.time() - semantic_start
        else:
            tasks = []
            task_names = []

            tasks.append(asyncio.create_task(
                self._run_with_timeout(semantic_retrieval_fn, timeout, "semantic")
            ))
            task_names.append("semantic")

            tasks.append(asyncio.create_task(
                self._run_with_timeout(graph_retrieval_fn, timeout, "graph")
            ))
            task_names.append("graph")

            results = await asyncio.gather(*tasks, return_exceptions=True)

            for name, result in zip(task_names, results):
                if isinstance(result, tuple) and len(result) == 2:
                    success, data = result
                    if name == "semantic":
                        stats["semantic_success"] = success
                        stats["semantic_time"] = data.get("elapsed", 0.0)
                        if success:
                            semantic_results = data.get("results", [])
                            stats["semantic_count"] = len(semantic_results)
                    elif name == "graph":
                        stats["graph_success"] = success
                        stats["graph_time"] = data.get("elapsed", 0.0)
                        if success:
                            graph_results = data.get("results", [])
                            stats["graph_count"] = len(graph_results)

        if not stats["semantic_success"] and not stats["graph_success"]:
            logger.warning("[Async Retrieval] 语义检索和图检索均失败，返回空结果")
            stats["total_time"] = time.time() - total_start
            return [], stats

        if enable_parallel_rerank and enrichment_fn and semantic_results:
            fusion_start = time.time()

            enriched_semantic_future = asyncio.create_task(
                enrichment_fn(semantic_results)
            )

            merged = self.merge_results(semantic_results, graph_results, intent)
            deduplicated = self.deduplicate(merged)

            try:
                enriched_semantic = await enriched_semantic_future
                enriched_map = {r.chunk_id: r for r in enriched_semantic}
                for res in deduplicated:
                    if res.source_type == "semantic" and res.chunk_id in enriched_map:
                        res.original_result = enriched_map[res.chunk_id]
            except Exception as e:
                logger.warning(f"[Async Retrieval] 结果丰富化并行失败: {str(e)}")

            reranked = self.rerank_results(query, deduplicated, top_k=k * 2)
            final, total_length = self.truncate_to_context_limit(
                reranked, max_length=max_context_length, preserve_order=True
            )
            if len(final) > k:
                final = final[:k]

            stats["fusion_time"] = time.time() - fusion_start
        else:
            fusion_start = time.time()

            if enrichment_fn and semantic_results:
                try:
                    semantic_results = await enrichment_fn(semantic_results)
                except Exception as e:
                    logger.warning(f"[Async Retrieval] 结果丰富化失败: {str(e)}")

            merged = self.merge_results(semantic_results, graph_results, intent)
            deduplicated = self.deduplicate(merged)
            reranked = self.rerank_results(query, deduplicated, top_k=k * 2)
            final, total_length = self.truncate_to_context_limit(
                reranked, max_length=max_context_length, preserve_order=True
            )
            if len(final) > k:
                final = final[:k]

            stats["fusion_time"] = time.time() - fusion_start

        stats["total_time"] = time.time() - total_start

        logger.debug(
            f"[Async Retrieval Fusion] query={query[:50]} intent={intent} "
            f"semantic={stats['semantic_count']} graph={stats['graph_count']} "
            f"final={len(final)} total_time={stats['total_time']:.3f}s "
            f"semantic_time={stats['semantic_time']:.3f}s "
            f"graph_time={stats['graph_time']:.3f}s"
        )

        return final, stats

    async def _run_with_timeout(
        self,
        fn: Callable[[], Awaitable[Any]],
        timeout: float,
        name: str,
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        带超时和计时的异步执行包装器

        Args:
            fn: 异步函数
            timeout: 超时时间（秒）
            name: 任务名称

        Returns:
            (是否成功, 结果字典)
        """
        import time

        start = time.time()
        try:
            results = await asyncio.wait_for(fn(), timeout=timeout)
            elapsed = time.time() - start
            return True, {"results": results, "elapsed": elapsed}
        except asyncio.TimeoutError:
            elapsed = time.time() - start
            logger.warning(f"[Async Retrieval] {name} 检索超时 ({timeout}s)")
            return False, {"elapsed": elapsed, "error": "timeout"}
        except Exception as e:
            elapsed = time.time() - start
            logger.warning(f"[Async Retrieval] {name} 检索失败: {str(e)}")
            return False, {"elapsed": elapsed, "error": str(e)}

    async def async_fuse_to_search_results_parallel(
        self,
        query: str,
        semantic_retrieval_fn: Callable[[], Awaitable[List[SearchResult]]],
        graph_retrieval_fn: Optional[Callable[[], Awaitable[List[UnifiedSearchResult]]]] = None,
        top_k: int = None,
        max_context_length: int = None,
        intent: Optional[IntentType] = None,
        timeout: float = 30.0,
        enable_parallel_rerank: bool = False,
        enrichment_fn: Optional[Callable[[List[SearchResult]], Awaitable[List[SearchResult]]]] = None,
    ) -> Tuple[List[SearchResult], Dict[str, Any]]:
        """
        异步并行融合检索，返回 SearchResult 格式

        Args:
            query: 查询文本
            semantic_retrieval_fn: 语义检索异步函数
            graph_retrieval_fn: 图检索异步函数（可选）
            top_k: 返回数量
            max_context_length: 最大上下文长度
            intent: 查询意图类型
            timeout: 单个检索超时时间（秒）
            enable_parallel_rerank: 是否启用重排序与结果丰富化并行
            enrichment_fn: 结果丰富化函数（可选）

        Returns:
            (融合后的 SearchResult 列表, 性能统计信息)
        """
        unified, stats = await self.async_fuse_parallel(
            query=query,
            semantic_retrieval_fn=semantic_retrieval_fn,
            graph_retrieval_fn=graph_retrieval_fn,
            top_k=top_k,
            max_context_length=max_context_length,
            intent=intent,
            timeout=timeout,
            enable_parallel_rerank=enable_parallel_rerank,
            enrichment_fn=enrichment_fn,
        )
        return [result.to_search_result() for result in unified], stats


def graph_result_to_unified(
    graph_context: Dict[str, Any],
    query: str
) -> List[UnifiedSearchResult]:
    """
    将知识图谱查询结果转换为 UnifiedSearchResult 格式
    
    Args:
        graph_context: 图谱上下文
        query: 查询文本
    
    Returns:
        UnifiedSearchResult 列表
    """
    results: List[UnifiedSearchResult] = []
    
    if not graph_context:
        return results
    
    nodes = graph_context.get("nodes", [])
    edges = graph_context.get("edges", [])
    meta = graph_context.get("meta", {})
    
    node_descriptions = []
    for node in nodes[:15]:
        name = node.get("name", "")
        entity_type = node.get("entity_type") or node.get("type") or "entity"
        properties = node.get("properties", {})
        
        description_parts = [f"实体: {name}"]
        if entity_type:
            description_parts.append(f"类型: {entity_type}")
        if isinstance(properties, dict):
            for key, value in properties.items():
                if key not in ("__file_ids", "entity_id", "file_id"):
                    description_parts.append(f"{key}: {value}")
        
        node_descriptions.append("\n".join(description_parts))
    
    if node_descriptions:
        content = "\n\n".join(node_descriptions)
        score = meta.get("score", 0.7)
        
        results.append(UnifiedSearchResult(
            content=content,
            source_type="graph",
            score=score,
            metadata={"node_count": len(nodes), "edge_count": len(edges)},
            original_result=graph_context
        ))
    
    mode = meta.get("mode")
    if mode in ("citation_path", "cites_check", "paper_citations"):
        if mode == "citation_path":
            path_display = meta.get("path_display", "")
            if path_display:
                results.append(UnifiedSearchResult(
                    content=f"引用路径: {path_display}",
                    source_type="graph",
                    score=0.95 if meta.get("found") else 0.5,
                    metadata={"mode": "citation_path"},
                    original_result=graph_context
                ))
        
        elif mode == "cites_check":
            cites_label = meta.get("cites_label", "")
            results.append(UnifiedSearchResult(
                content=f"引用检查结果: {cites_label}",
                source_type="graph",
                score=0.95 if meta.get("cites") else 0.5,
                metadata={"mode": "cites_check"},
                original_result=graph_context
            ))
        
        elif mode == "paper_citations":
            citation_titles = meta.get("citation_titles", [])
            if citation_titles:
                content = "\n".join([f"- {title}" for title in citation_titles[:20]])
                results.append(UnifiedSearchResult(
                    content=f"引用文献列表:\n{content}",
                    source_type="graph",
                    score=0.9,
                    metadata={"mode": "paper_citations", "count": len(citation_titles)},
                    original_result=graph_context
                ))
    
    return results


_default_fusion_service: Optional[RetrievalFusionService] = None


def get_retrieval_fusion_service() -> RetrievalFusionService:
    """获取检索融合服务单例"""
    global _default_fusion_service
    if _default_fusion_service is None:
        _default_fusion_service = RetrievalFusionService()
    return _default_fusion_service


def fuse_retrieval_results(
    query: str,
    semantic_results: List[SearchResult],
    graph_results: List[UnifiedSearchResult] = None,
    top_k: int = None,
    max_context_length: int = None,
    intent: Optional[IntentType] = None
) -> List[SearchResult]:
    """
    融合检索结果（便捷函数，向后兼容）
    
    Args:
        query: 查询文本
        semantic_results: 语义检索结果
        graph_results: 图检索结果
        top_k: 返回数量
        max_context_length: 最大上下文长度
        intent: 查询意图类型
    
    Returns:
        融合后的 SearchResult 列表
    """
    service = get_retrieval_fusion_service()
    return service.fuse_to_search_results(
        query=query,
        semantic_results=semantic_results,
        graph_results=graph_results,
        top_k=top_k,
        max_context_length=max_context_length,
        intent=intent
    )


async def async_fuse_retrieval_parallel(
    query: str,
    semantic_retrieval_fn: Callable[[], Awaitable[List[SearchResult]]],
    graph_retrieval_fn: Optional[Callable[[], Awaitable[List[UnifiedSearchResult]]]] = None,
    top_k: int = None,
    max_context_length: int = None,
    intent: Optional[IntentType] = None,
    timeout: float = 30.0,
    enable_parallel_rerank: bool = False,
    enrichment_fn: Optional[Callable[[List[SearchResult]], Awaitable[List[SearchResult]]]] = None,
) -> Tuple[List[SearchResult], Dict[str, Any]]:
    """
    异步并行融合检索结果（便捷函数）

    同时发起图检索和语义检索请求，等待两者都完成后进行融合。
    支持超时保护和降级策略。

    Args:
        query: 查询文本
        semantic_retrieval_fn: 语义检索异步函数
        graph_retrieval_fn: 图检索异步函数（可选）
        top_k: 返回数量
        max_context_length: 最大上下文长度
        intent: 查询意图类型
        timeout: 单个检索超时时间（秒）
        enable_parallel_rerank: 是否启用重排序与结果丰富化并行
        enrichment_fn: 结果丰富化函数（可选）

    Returns:
        (融合后的 SearchResult 列表, 性能统计信息)
    """
    service = get_retrieval_fusion_service()
    return await service.async_fuse_to_search_results_parallel(
        query=query,
        semantic_retrieval_fn=semantic_retrieval_fn,
        graph_retrieval_fn=graph_retrieval_fn,
        top_k=top_k,
        max_context_length=max_context_length,
        intent=intent,
        timeout=timeout,
        enable_parallel_rerank=enable_parallel_rerank,
        enrichment_fn=enrichment_fn,
    )