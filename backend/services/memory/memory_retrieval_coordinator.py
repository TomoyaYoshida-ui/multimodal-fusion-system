"""
Memory Retrieval Coordinator - 记忆检索协调器

实现统一记忆池与文档检索的协同检索逻辑：
- 短期记忆（当前会话对话历史）
- 中期记忆（文档向量库）
- 长期记忆（重要事实库）
- 外部文档检索（现有search_service）
"""

import math
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from config.settings import settings
from services.memory.unified_memory_pool import (
    MemoryTier,
    MemoryType,
    MemorySource,
    UnifiedMemoryEntry,
    UnifiedMemoryPool,
    MemorySearchResult,
)

if TYPE_CHECKING:
    from services.search.search_service import (
        SearchFilter,
        SearchResult,
        SearchService,
    )

logger = logging.getLogger(__name__)


@dataclass
class RetrievalSourceWeights:
    """检索来源权重配置"""

    short_term: float = 0.3
    document: float = 0.4
    long_term: float = 0.2
    external: float = 0.1


@dataclass
class ScoringWeights:
    """评分权重配置"""

    semantic: float = 0.5
    importance: float = 0.3
    recency: float = 0.2


@dataclass
class CoordinatorSearchResult:
    """协调器检索结果"""

    entry: UnifiedMemoryEntry
    source_tier: str
    semantic_score: float = 0.0
    importance_score: float = 0.0
    recency_score: float = 0.0
    source_weight: float = 0.0
    final_score: float = 0.0
    original_result: Optional[Any] = None


class MemoryRetrievalCoordinator:
    """
    记忆检索协调器

    实现统一记忆池与文档检索的协同检索逻辑，
    融合多个来源的检索结果并进行智能排序。
    """

    def __init__(
        self,
        memory_pool: "UnifiedMemoryPool" = None,
        search_service: "SearchService" = None,
        source_weights: "RetrievalSourceWeights" = None,
        scoring_weights: "ScoringWeights" = None,
        deduplication_threshold: float = 0.85,
        time_decay_half_life_days: float = 7.0,
    ):
        """
        初始化记忆检索协调器

        Args:
            memory_pool: 统一记忆池实例
            search_service: 检索服务实例
            source_weights: 来源权重配置
            scoring_weights: 评分权重配置
            deduplication_threshold: 去重阈值（内容相似度）
            time_decay_half_life_days: 时间衰减半衰期（天）
        """
        self._memory_pool = memory_pool or UnifiedMemoryPool()
        self._search_service = search_service
        self._source_weights = source_weights or RetrievalSourceWeights(
            short_term=settings.MEMORY_SHORT_TERM_WEIGHT,
            document=settings.MEMORY_DOCUMENT_WEIGHT,
            long_term=settings.MEMORY_LONG_TERM_WEIGHT,
            external=settings.MEMORY_EXTERNAL_WEIGHT,
        )
        self._scoring_weights = scoring_weights or ScoringWeights(
            semantic=settings.MEMORY_SEMANTIC_WEIGHT,
            importance=settings.MEMORY_IMPORTANCE_WEIGHT,
            recency=settings.MEMORY_RECENCY_WEIGHT,
        )
        self._deduplication_threshold = deduplication_threshold
        self._time_decay_half_life_days = time_decay_half_life_days

        self._conversation_memories: Dict[str, List[UnifiedMemoryEntry]] = {}

    @property
    def search_service(self):
        """获取检索服务（懒加载）"""
        if self._search_service is None:
            from services.search.search_service import get_search_service
            self._search_service = get_search_service()
        return self._search_service

    @property
    def memory_pool(self) -> UnifiedMemoryPool:
        """获取统一记忆池"""
        return self._memory_pool

    async def unified_search(
        self,
        query: str,
        conversation_id: Optional[str] = None,
        top_k: int = 10,
        query_embedding: Optional[List[float]] = None,
        database_id: Optional[str] = None,
        use_external_search: bool = False,
    ) -> List[UnifiedMemoryEntry]:
        """
        统一协同检索

        同时从以下来源检索：
        - 短期记忆（当前会话对话历史）
        - 中期记忆（文档向量库）
        - 长期记忆（重要事实库）
        - 外部文档检索（可选）

        Args:
            query: 查询文本
            conversation_id: 会话ID
            top_k: 返回结果数量
            query_embedding: 查询向量（可选）
            database_id: 知识库ID（用于文档检索）
            use_external_search: 是否使用外部搜索

        Returns:
            统一记忆条目列表，按综合评分排序
        """
        if not query or not query.strip():
            return []

        all_results: List[CoordinatorSearchResult] = []

        short_term_results = self._search_short_term(
            query, conversation_id, query_embedding
        )
        all_results.extend(short_term_results)

        long_term_results = self._search_long_term(
            query, query_embedding
        )
        all_results.extend(long_term_results)

        document_results = await self._search_documents(
            query, database_id, top_k, query_embedding
        )
        all_results.extend(document_results)

        if use_external_search and settings.QA_EXTERNAL_SEARCH_ENABLED:
            external_results = await self._search_external(
                query, top_k=settings.QA_EXTERNAL_SEARCH_TOP_K
            )
            all_results.extend(external_results)

        deduplicated = self._deduplicate_results(all_results)

        deduplicated.sort(key=lambda x: x.final_score, reverse=True)

        top_results = deduplicated[:top_k]

        for result in top_results:
            self._record_memory_access(result.entry.id)

        return [r.entry for r in top_results]

    def _search_short_term(
        self,
        query: str,
        conversation_id: Optional[str],
        query_embedding: Optional[List[float]],
    ) -> List[CoordinatorSearchResult]:
        """
        检索短期记忆（当前会话对话历史）

        Args:
            query: 查询文本
            conversation_id: 会话ID
            query_embedding: 查询向量

        Returns:
            协调器检索结果列表
        """
        results: List[CoordinatorSearchResult] = []

        if not conversation_id:
            return results

        try:
            memory_results = self._memory_pool.search(
                query=query,
                top_k=20,
                memory_types=[MemoryType.CONVERSATION_TURN],
                conversation_id=conversation_id,
                query_embedding=query_embedding,
            )

            for mr in memory_results:
                if mr.entry.tier == MemoryTier.SHORT_TERM:
                    final_score = self._compute_final_score(
                        semantic_score=mr.semantic_score,
                        importance_score=mr.importance_score,
                        recency_score=mr.recency_score,
                        source_weight=self._source_weights.short_term,
                    )
                    results.append(
                        CoordinatorSearchResult(
                            entry=mr.entry,
                            source_tier="short_term",
                            semantic_score=mr.semantic_score,
                            importance_score=mr.importance_score,
                            recency_score=mr.recency_score,
                            source_weight=self._source_weights.short_term,
                            final_score=final_score,
                            original_result=mr,
                        )
                    )

            logger.debug(f"Short-term memory search returned {len(results)} results")
        except Exception as e:
            logger.warning(f"Short-term memory search failed: {e}")

        return results

    def _search_long_term(
        self,
        query: str,
        query_embedding: Optional[List[float]],
    ) -> List[CoordinatorSearchResult]:
        """
        检索长期记忆（重要事实库）

        Args:
            query: 查询文本
            query_embedding: 查询向量

        Returns:
            协调器检索结果列表
        """
        results: List[CoordinatorSearchResult] = []

        try:
            memory_results = self._memory_pool.search(
                query=query,
                top_k=20,
                memory_types=[MemoryType.FACTOID, MemoryType.USER_PREFERENCE],
                query_embedding=query_embedding,
            )

            for mr in memory_results:
                if mr.entry.tier == MemoryTier.LONG_TERM:
                    final_score = self._compute_final_score(
                        semantic_score=mr.semantic_score,
                        importance_score=mr.importance_score,
                        recency_score=mr.recency_score,
                        source_weight=self._source_weights.long_term,
                    )
                    results.append(
                        CoordinatorSearchResult(
                            entry=mr.entry,
                            source_tier="long_term",
                            semantic_score=mr.semantic_score,
                            importance_score=mr.importance_score,
                            recency_score=mr.recency_score,
                            source_weight=self._source_weights.long_term,
                            final_score=final_score,
                            original_result=mr,
                        )
                    )

            logger.debug(f"Long-term memory search returned {len(results)} results")
        except Exception as e:
            logger.warning(f"Long-term memory search failed: {e}")

        return results

    async def _search_documents(
        self,
        query: str,
        database_id: Optional[str],
        top_k: int,
        query_embedding: Optional[List[float]],
    ) -> List[CoordinatorSearchResult]:
        """
        检索中期记忆（文档向量库）

        Args:
            query: 查询文本
            database_id: 知识库ID
            top_k: 返回结果数量
            query_embedding: 查询向量

        Returns:
            协调器检索结果列表
        """
        results: List[CoordinatorSearchResult] = []

        if not database_id:
            return results

        try:
            from services.search.search_service import SearchFilter
            search_filter = SearchFilter(database_id=database_id)
            search_results = await self.search_service.semantic_search(
                query=query,
                database_id=database_id,
                top_k=top_k * 2,
                filters=search_filter,
            )

            now = datetime.utcnow()
            for sr in search_results:
                memory_entry = self._search_result_to_memory_entry(sr)

                semantic_score = max(0.0, min(1.0, sr.score))
                importance_score = self._estimate_document_importance(sr)
                recency_score = self._compute_recency_score(memory_entry, now)

                final_score = self._compute_final_score(
                    semantic_score=semantic_score,
                    importance_score=importance_score,
                    recency_score=recency_score,
                    source_weight=self._source_weights.document,
                )

                results.append(
                    CoordinatorSearchResult(
                        entry=memory_entry,
                        source_tier="document",
                        semantic_score=semantic_score,
                        importance_score=importance_score,
                        recency_score=recency_score,
                        source_weight=self._source_weights.document,
                        final_score=final_score,
                        original_result=sr,
                    )
                )

            logger.debug(f"Document search returned {len(results)} results")
        except Exception as e:
            logger.warning(f"Document search failed: {e}")

        return results

    async def _search_external(
        self,
        query: str,
        top_k: int = 3,
    ) -> List[CoordinatorSearchResult]:
        """
        检索外部文档（Zhuai学术搜索）

        Args:
            query: 查询文本
            top_k: 返回结果数量

        Returns:
            协调器检索结果列表
        """
        results: List[CoordinatorSearchResult] = []

        try:
            from services.zhuai_service import get_zhuai_service

            zhuai = get_zhuai_service()
            if not zhuai.is_available():
                return results

            papers = await zhuai.search(query=query, max_results=top_k)

            now = datetime.utcnow()
            for idx, paper in enumerate(papers[:top_k]):
                title = paper.get("title", "")
                authors = paper.get("authors", "")
                abstract = paper.get("abstract", "") or ""
                source = paper.get("source", "external")

                content = f"标题: {title}\n作者: {authors}\n摘要: {abstract}"
                if len(content) > 2000:
                    content = content[:2000] + "..."

                memory_entry = UnifiedMemoryEntry(
                    id=f"external_{idx}_{hash(query) % 10000}",
                    content=content,
                    memory_type=MemoryType.DOCUMENT_CHUNK,
                    source=MemorySource.WEBCRAWL,
                    metadata={
                        "title": title,
                        "authors": authors,
                        "source": source,
                        "is_external": True,
                    },
                    importance=0.5,
                    tier=MemoryTier.MEDIUM_TERM,
                )

                semantic_score = 0.7 + (0.1 / (idx + 1))
                importance_score = 0.5
                recency_score = 0.8

                final_score = self._compute_final_score(
                    semantic_score=semantic_score,
                    importance_score=importance_score,
                    recency_score=recency_score,
                    source_weight=self._source_weights.external,
                )

                results.append(
                    CoordinatorSearchResult(
                        entry=memory_entry,
                        source_tier="external",
                        semantic_score=semantic_score,
                        importance_score=importance_score,
                        recency_score=recency_score,
                        source_weight=self._source_weights.external,
                        final_score=final_score,
                        original_result=paper,
                    )
                )

            logger.debug(f"External search returned {len(results)} results")
        except Exception as e:
            logger.warning(f"External search failed: {e}")

        return results

    def _compute_final_score(
        self,
        semantic_score: float,
        importance_score: float,
        recency_score: float,
        source_weight: float,
    ) -> float:
        """
        计算最终综合评分

        混合评分 = 来源权重 × (语义相似度×语义权重 + 重要性×重要性权重 + 时效性×时效性权重)

        Args:
            semantic_score: 语义相似度分数
            importance_score: 重要性分数
            recency_score: 时效性分数
            source_weight: 来源权重

        Returns:
            最终综合评分
        """
        base_score = (
            self._scoring_weights.semantic * semantic_score
            + self._scoring_weights.importance * importance_score
            + self._scoring_weights.recency * recency_score
        )
        return source_weight * base_score

    def _deduplicate_results(
        self, results: List[CoordinatorSearchResult]
    ) -> List[CoordinatorSearchResult]:
        """
        基于内容相似度进行去重

        Args:
            results: 检索结果列表

        Returns:
            去重后的结果列表
        """
        if len(results) <= 1:
            return results

        unique_results: List[CoordinatorSearchResult] = []

        for result in results:
            is_duplicate = False

            for unique in unique_results:
                similarity = self._text_similarity(
                    result.entry.content, unique.entry.content
                )
                if similarity >= self._deduplication_threshold:
                    is_duplicate = True
                    if result.final_score > unique.final_score:
                        unique_results.remove(unique)
                        unique_results.append(result)
                    break

            if not is_duplicate:
                unique_results.append(result)

        logger.debug(
            f"Deduplication: {len(results)} -> {len(unique_results)} results"
        )
        return unique_results

    def _text_similarity(self, text1: str, text2: str) -> float:
        """
        计算两个文本的相似度（基于词重叠）

        Args:
            text1: 文本1
            text2: 文本2

        Returns:
            相似度分数 [0, 1]
        """
        if not text1 or not text2:
            return 0.0

        tokens1 = set(text1.lower().split())
        tokens2 = set(text2.lower().split())

        if not tokens1 or not tokens2:
            return 0.0

        intersection = tokens1 & tokens2
        union = tokens1 | tokens2

        if not union:
            return 0.0

        return len(intersection) / len(union)

    def _search_result_to_memory_entry(
        self, search_result: "SearchResult"
    ) -> "UnifiedMemoryEntry":
        """
        将检索结果转换为统一记忆条目

        Args:
            search_result: 检索结果

        Returns:
            统一记忆条目
        """
        metadata: Dict[str, Any] = {}

        if search_result.metadata:
            if hasattr(search_result.metadata, "to_dict"):
                metadata.update(search_result.metadata.to_dict())
            else:
                metadata.update(vars(search_result.metadata))

        if search_result.file_metadata:
            metadata["file_id"] = search_result.file_metadata.file_id
            metadata["filename"] = search_result.file_metadata.filename
            metadata["file_type"] = search_result.file_metadata.file_type

        if search_result.modality != "text":
            metadata["modality"] = search_result.modality
            if search_result.start_time is not None:
                metadata["start_time"] = search_result.start_time
            if search_result.end_time is not None:
                metadata["end_time"] = search_result.end_time
            if search_result.speaker_id:
                metadata["speaker_id"] = search_result.speaker_id

        return UnifiedMemoryEntry(
            id=search_result.chunk_id,
            content=search_result.content,
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
            metadata=metadata,
            importance=0.5,
            tier=MemoryTier.MEDIUM_TERM,
        )

    def _estimate_document_importance(
        self, search_result: "SearchResult"
    ) -> float:
        """
        估算文档片段的重要性

        Args:
            search_result: 检索结果

        Returns:
            重要性分数 [0, 1]
        """
        importance = 0.5

        content_length = len(search_result.content)
        if content_length > 500:
            importance += 0.1
        elif content_length < 100:
            importance -= 0.1

        if search_result.metadata and hasattr(search_result.metadata, "section"):
            section = search_result.metadata.section
            if section and ("摘要" in section or "abstract" in section.lower()):
                importance += 0.15
            elif section and ("结论" in section or "conclusion" in section.lower()):
                importance += 0.1

        return max(0.0, min(1.0, importance))

    def _compute_recency_score(
        self, entry: UnifiedMemoryEntry, now: Optional[datetime] = None
    ) -> float:
        """
        计算时效性分数

        Args:
            entry: 记忆条目
            now: 当前时间

        Returns:
            时效性分数 [0, 1]
        """
        if now is None:
            now = datetime.utcnow()

        delta = now - entry.last_accessed
        days = delta.total_seconds() / 86400.0

        if days <= 0:
            return 1.0

        decay = math.pow(0.5, days / self._time_decay_half_life_days)
        return max(0.0, min(1.0, decay))

    def add_conversation_turn(
        self,
        conversation_id: str,
        role: str,
        content: str,
        importance: Optional[float] = None,
    ) -> str:
        """
        添加对话轮次到记忆

        Args:
            conversation_id: 会话ID
            role: 角色（user/assistant）
            content: 内容
            importance: 重要性（自动判断时为None）

        Returns:
            记忆条目ID
        """
        if importance is None:
            importance = self._estimate_conversation_importance(content, role)

        entry = UnifiedMemoryEntry(
            id="",
            content=content,
            memory_type=MemoryType.CONVERSATION_TURN,
            source=MemorySource.CONVERSATION,
            metadata={
                "role": role,
                "conversation_id": conversation_id,
            },
            importance=importance,
            conversation_id=conversation_id,
        )

        memory_id = self._memory_pool.add_memory(entry)

        if conversation_id not in self._conversation_memories:
            self._conversation_memories[conversation_id] = []
        self._conversation_memories[conversation_id].append(entry)

        self._maybe_promote_to_long_term(entry)

        logger.debug(
            f"Added conversation turn: conversation_id={conversation_id}, "
            f"role={role}, importance={importance:.2f}"
        )

        return memory_id

    def _estimate_conversation_importance(
        self, content: str, role: str
    ) -> float:
        """
        估算对话内容的重要性

        Args:
            content: 对话内容
            role: 角色

        Returns:
            重要性分数 [0, 1]
        """
        importance = 0.3

        content_length = len(content)
        if content_length > 200:
            importance += 0.1
        elif content_length > 500:
            importance += 0.15

        high_value_patterns = [
            "总结", "结论", "关键", "重要", "注意",
            "summary", "conclusion", "important", "key",
            "记住", "不要忘记", "请记住",
        ]
        for pattern in high_value_patterns:
            if pattern.lower() in content.lower():
                importance += 0.15
                break

        if role == "assistant":
            importance += 0.05

        question_words = ["?", "？", "什么", "怎么", "如何", "为什么", "哪里", "谁"]
        is_question = any(w in content for w in question_words)
        if is_question:
            importance += 0.1

        return max(0.1, min(0.9, importance))

    def _maybe_promote_to_long_term(self, entry: UnifiedMemoryEntry) -> None:
        """
        根据重要性判断是否晋升为长期记忆

        Args:
            entry: 记忆条目
        """
        if entry.importance >= settings.MEMORY_LONG_TERM_IMPORTANCE_THRESHOLD:
            self._memory_pool.update_importance(entry.id, entry.importance)
            logger.debug(f"Memory promoted to long-term: {entry.id}")

    def mark_important(self, memory_id: str, importance: float = 0.9) -> bool:
        """
        手动标注重要记忆

        Args:
            memory_id: 记忆ID
            importance: 重要性分数

        Returns:
            是否成功
        """
        success = self._memory_pool.update_importance(
            memory_id, max(0.0, min(1.0, importance))
        )
        if success:
            logger.info(f"Memory marked as important: {memory_id}, importance={importance}")
        return success

    def _record_memory_access(self, memory_id: str) -> None:
        """
        记录记忆访问，更新访问时间和重要性

        Args:
            memory_id: 记忆ID
        """
        entry = self._memory_pool.get_memory_by_id(memory_id)
        if entry:
            if entry.access_count > 0 and entry.access_count % 5 == 0:
                new_importance = min(1.0, entry.importance + 0.05)
                self._memory_pool.update_importance(memory_id, new_importance)
                logger.debug(
                    f"Memory importance increased due to frequent access: "
                    f"{memory_id}, access_count={entry.access_count}"
                )

    def save_conversation_summary(
        self,
        conversation_id: str,
        summary: str,
        key_points: Optional[List[str]] = None,
    ) -> str:
        """
        对话结束后保存重要对话内容摘要

        Args:
            conversation_id: 会话ID
            summary: 对话摘要
            key_points: 关键点列表

        Returns:
            记忆条目ID
        """
        content = summary
        if key_points:
            content += "\n\n关键点:\n" + "\n".join(f"- {kp}" for kp in key_points)

        entry = UnifiedMemoryEntry(
            id="",
            content=content,
            memory_type=MemoryType.FACTOID,
            source=MemorySource.CONVERSATION,
            metadata={
                "conversation_id": conversation_id,
                "summary": summary,
                "key_points": key_points or [],
                "is_conversation_summary": True,
            },
            importance=0.8,
            tier=MemoryTier.LONG_TERM,
            conversation_id=conversation_id,
        )

        memory_id = self._memory_pool.add_memory(entry)
        logger.info(
            f"Conversation summary saved: conversation_id={conversation_id}, "
            f"memory_id={memory_id}"
        )

        return memory_id

    def prune_expired_memories(self) -> int:
        """
        定期清理过期记忆

        Returns:
            清理的记忆数量
        """
        pruned = self._memory_pool.prune_expired()
        logger.info(f"Pruned {pruned} expired memories")
        return pruned

    def get_conversation_history(
        self, conversation_id: str, limit: int = 20
    ) -> List[UnifiedMemoryEntry]:
        """
        获取会话历史记忆

        Args:
            conversation_id: 会话ID
            limit: 返回数量限制

        Returns:
            记忆条目列表
        """
        return self._memory_pool.get_short_term_memories(conversation_id)[:limit]

    def get_coordinator_stats(self) -> Dict[str, Any]:
        """
        获取协调器统计信息

        Returns:
            统计信息字典
        """
        pool_stats = self._memory_pool.get_memory_stats()
        return {
            "memory_pool": pool_stats,
            "source_weights": {
                "short_term": self._source_weights.short_term,
                "document": self._source_weights.document,
                "long_term": self._source_weights.long_term,
                "external": self._source_weights.external,
            },
            "scoring_weights": {
                "semantic": self._scoring_weights.semantic,
                "importance": self._scoring_weights.importance,
                "recency": self._scoring_weights.recency,
            },
            "deduplication_threshold": self._deduplication_threshold,
            "active_conversations": len(self._conversation_memories),
        }


_coordinator: Optional[MemoryRetrievalCoordinator] = None


def get_memory_retrieval_coordinator() -> MemoryRetrievalCoordinator:
    """获取记忆检索协调器单例"""
    global _coordinator
    if _coordinator is None:
        _coordinator = MemoryRetrievalCoordinator()
    return _coordinator
