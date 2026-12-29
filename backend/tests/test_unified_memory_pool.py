"""
单元测试：统一记忆池 (Unified Memory Pool)
测试统一数据模型、记忆分层、检索策略等核心功能
"""

import math
import os
import sys
import uuid
from datetime import datetime, timedelta
from typing import List

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from services.memory.unified_memory_pool import (
    MemorySearchResult,
    MemorySource,
    MemoryTier,
    MemoryType,
    UnifiedMemoryEntry,
    UnifiedMemoryPool,
    MemoryPoolStats,
    _cosine_similarity,
    _simple_text_overlap,
)


class TestUnifiedMemoryEntry:
    """测试统一记忆条目数据模型"""

    def test_create_entry_basic(self):
        entry = UnifiedMemoryEntry(
            id="test-001",
            content="测试记忆内容",
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
        )
        assert entry.id == "test-001"
        assert entry.content == "测试记忆内容"
        assert entry.memory_type == MemoryType.DOCUMENT_CHUNK
        assert entry.source == MemorySource.UPLOADED_DOC
        assert entry.importance == 0.5
        assert entry.access_count == 0
        assert isinstance(entry.created_at, datetime)
        assert isinstance(entry.last_accessed, datetime)

    def test_create_entry_with_metadata(self):
        metadata = {"file_id": "file-001", "page_number": 5, "section": "简介"}
        entry = UnifiedMemoryEntry(
            id="test-002",
            content="带元数据的记忆",
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
            metadata=metadata,
            importance=0.8,
        )
        assert entry.metadata["file_id"] == "file-001"
        assert entry.metadata["page_number"] == 5
        assert entry.importance == 0.8

    def test_create_entry_with_embedding(self):
        embedding = [0.1, 0.2, 0.3, 0.4, 0.5]
        entry = UnifiedMemoryEntry(
            id="test-003",
            content="带向量的记忆",
            memory_type=MemoryType.FACTOID,
            source=MemorySource.EXTERNAL_KG,
            embedding=embedding,
        )
        assert entry.embedding == embedding

    def test_to_dict_and_from_dict(self):
        entry = UnifiedMemoryEntry(
            id="test-004",
            content="序列化测试",
            memory_type=MemoryType.CONVERSATION_TURN,
            source=MemorySource.CONVERSATION,
            metadata={"speaker": "user"},
            importance=0.6,
            conversation_id="conv-001",
        )
        entry.access_count = 5

        d = entry.to_dict()
        assert d["id"] == "test-004"
        assert d["memory_type"] == "conversation_turn"
        assert d["source"] == "conversation"
        assert d["importance"] == 0.6
        assert d["access_count"] == 5

        restored = UnifiedMemoryEntry.from_dict(d)
        assert restored.id == entry.id
        assert restored.content == entry.content
        assert restored.memory_type == entry.memory_type
        assert restored.source == entry.source
        assert restored.importance == entry.importance
        assert restored.access_count == entry.access_count
        assert restored.conversation_id == entry.conversation_id

    def test_memory_type_enum_values(self):
        assert MemoryType.DOCUMENT_CHUNK.value == "document_chunk"
        assert MemoryType.CONVERSATION_TURN.value == "conversation_turn"
        assert MemoryType.FACTOID.value == "factoid"
        assert MemoryType.USER_PREFERENCE.value == "user_preference"

    def test_memory_source_enum_values(self):
        assert MemorySource.UPLOADED_DOC.value == "uploaded_doc"
        assert MemorySource.WEBCRAWL.value == "webcrawl"
        assert MemorySource.CONVERSATION.value == "conversation"
        assert MemorySource.EXTERNAL_KG.value == "external_kg"


class TestCosineSimilarity:
    """测试余弦相似度计算"""

    def test_identical_vectors(self):
        v = [1.0, 0.0, 0.0]
        assert _cosine_similarity(v, v) == pytest.approx(1.0)

    def test_orthogonal_vectors(self):
        v1 = [1.0, 0.0]
        v2 = [0.0, 1.0]
        assert _cosine_similarity(v1, v2) == pytest.approx(0.0)

    def test_opposite_vectors(self):
        v1 = [1.0, 0.0]
        v2 = [-1.0, 0.0]
        assert _cosine_similarity(v1, v2) == pytest.approx(-1.0)

    def test_different_dimensions(self):
        v1 = [1.0, 2.0]
        v2 = [1.0, 2.0, 3.0]
        assert _cosine_similarity(v1, v2) == 0.0

    def test_empty_vectors(self):
        assert _cosine_similarity([], []) == 0.0

    def test_zero_vector(self):
        v1 = [0.0, 0.0]
        v2 = [1.0, 2.0]
        assert _cosine_similarity(v1, v2) == 0.0


class TestSimpleTextOverlap:
    """测试文本重叠计算"""

    def test_full_overlap(self):
        query = "python programming"
        content = "python programming language"
        score = _simple_text_overlap(query, content)
        assert score == 1.0

    def test_partial_overlap(self):
        query = "python programming language"
        content = "python is great"
        score = _simple_text_overlap(query, content)
        assert 0 < score < 1.0

    def test_no_overlap(self):
        query = "java programming"
        content = "python is great"
        score = _simple_text_overlap(query, content)
        assert score == 0.0

    def test_empty_query(self):
        score = _simple_text_overlap("", "some content")
        assert score == 0.0


class TestUnifiedMemoryPool:
    """测试统一记忆池管理器"""

    def test_initialization(self):
        pool = UnifiedMemoryPool()
        stats = pool.get_memory_stats()
        assert stats.total_memories == 0
        assert stats.total_accesses == 0

    def test_add_memory_generates_id(self):
        pool = UnifiedMemoryPool()
        entry = UnifiedMemoryEntry(
            id="",
            content="自动生成ID测试",
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
        )
        memory_id = pool.add_memory(entry)
        assert memory_id != ""
        assert pool.get_memory_by_id(memory_id) is not None

    def test_add_memory_preserves_id(self):
        pool = UnifiedMemoryPool()
        entry = UnifiedMemoryEntry(
            id="custom-id-001",
            content="自定义ID测试",
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
        )
        memory_id = pool.add_memory(entry)
        assert memory_id == "custom-id-001"

    def test_add_memories_batch(self):
        pool = UnifiedMemoryPool()
        entries = [
            UnifiedMemoryEntry(
                id="",
                content=f"批量记忆 {i}",
                memory_type=MemoryType.DOCUMENT_CHUNK,
                source=MemorySource.UPLOADED_DOC,
            )
            for i in range(5)
        ]
        ids = pool.add_memories(entries)
        assert len(ids) == 5
        stats = pool.get_memory_stats()
        assert stats.total_memories == 5

    def test_get_memory_by_id(self):
        pool = UnifiedMemoryPool()
        entry = UnifiedMemoryEntry(
            id="mem-001",
            content="获取测试",
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
        )
        pool.add_memory(entry)

        retrieved = pool.get_memory_by_id("mem-001")
        assert retrieved is not None
        assert retrieved.content == "获取测试"
        assert retrieved.access_count == 1

    def test_get_memory_by_id_not_found(self):
        pool = UnifiedMemoryPool()
        assert pool.get_memory_by_id("nonexistent") is None

    def test_delete_memory(self):
        pool = UnifiedMemoryPool()
        entry = UnifiedMemoryEntry(
            id="del-001",
            content="待删除",
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
        )
        pool.add_memory(entry)
        assert pool.get_memory_stats().total_memories == 1

        result = pool.delete_memory("del-001")
        assert result is True
        assert pool.get_memory_stats().total_memories == 0
        assert pool.get_memory_by_id("del-001") is None

    def test_delete_memory_not_found(self):
        pool = UnifiedMemoryPool()
        result = pool.delete_memory("nonexistent")
        assert result is False

    def test_update_importance(self):
        pool = UnifiedMemoryPool()
        entry = UnifiedMemoryEntry(
            id="imp-001",
            content="重要性测试",
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
            importance=0.3,
        )
        pool.add_memory(entry)

        result = pool.update_importance("imp-001", 0.9)
        assert result is True
        updated = pool.get_memory_by_id("imp-001")
        assert updated.importance == pytest.approx(0.9)

    def test_update_importance_clamps_values(self):
        pool = UnifiedMemoryPool()
        entry = UnifiedMemoryEntry(
            id="imp-002",
            content="重要性范围测试",
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
            importance=0.5,
        )
        pool.add_memory(entry)

        pool.update_importance("imp-002", 1.5)
        assert pool.get_memory_by_id("imp-002").importance == pytest.approx(1.0)

        pool.update_importance("imp-002", -0.5)
        assert pool.get_memory_by_id("imp-002").importance == pytest.approx(0.0)

    def test_update_importance_not_found(self):
        pool = UnifiedMemoryPool()
        result = pool.update_importance("nonexistent", 0.5)
        assert result is False


class TestMemoryTierAssignment:
    """测试记忆分层策略"""

    def test_high_importance_becomes_long_term(self):
        pool = UnifiedMemoryPool(long_term_importance_threshold=0.7)
        entry = UnifiedMemoryEntry(
            id="tier-001",
            content="高重要性记忆",
            memory_type=MemoryType.FACTOID,
            source=MemorySource.EXTERNAL_KG,
            importance=0.8,
        )
        pool.add_memory(entry)
        assert entry.tier == MemoryTier.LONG_TERM

    def test_conversation_turn_is_short_term(self):
        pool = UnifiedMemoryPool()
        entry = UnifiedMemoryEntry(
            id="tier-002",
            content="对话记忆",
            memory_type=MemoryType.CONVERSATION_TURN,
            source=MemorySource.CONVERSATION,
            conversation_id="conv-001",
        )
        pool.add_memory(entry)
        assert entry.tier == MemoryTier.SHORT_TERM

    def test_normal_document_is_medium_term(self):
        pool = UnifiedMemoryPool()
        entry = UnifiedMemoryEntry(
            id="tier-003",
            content="普通文档",
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
            importance=0.5,
        )
        pool.add_memory(entry)
        assert entry.tier == MemoryTier.MEDIUM_TERM

    def test_importance_promotes_to_long_term(self):
        pool = UnifiedMemoryPool(long_term_importance_threshold=0.7)
        entry = UnifiedMemoryEntry(
            id="tier-004",
            content="晋升测试",
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
            importance=0.5,
        )
        pool.add_memory(entry)
        assert entry.tier == MemoryTier.MEDIUM_TERM

        pool.update_importance("tier-004", 0.8)
        assert entry.tier == MemoryTier.LONG_TERM

    def test_importance_demotes_from_long_term(self):
        pool = UnifiedMemoryPool(long_term_importance_threshold=0.7)
        entry = UnifiedMemoryEntry(
            id="tier-005",
            content="降级测试",
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
            importance=0.8,
        )
        pool.add_memory(entry)
        assert entry.tier == MemoryTier.LONG_TERM

        pool.update_importance("tier-005", 0.5)
        assert entry.tier == MemoryTier.MEDIUM_TERM


class TestMemorySearch:
    """测试记忆检索功能"""

    def test_search_returns_results(self):
        pool = UnifiedMemoryPool()
        pool.add_memory(
            UnifiedMemoryEntry(
                id="s-001",
                content="python programming language tutorial",
                memory_type=MemoryType.DOCUMENT_CHUNK,
                source=MemorySource.UPLOADED_DOC,
            )
        )
        results = pool.search("python programming", top_k=5)
        assert len(results) > 0
        assert isinstance(results[0], MemorySearchResult)

    def test_search_sorted_by_final_score(self):
        pool = UnifiedMemoryPool()
        pool.add_memory(
            UnifiedMemoryEntry(
                id="s-002",
                content="python programming language",
                memory_type=MemoryType.DOCUMENT_CHUNK,
                source=MemorySource.UPLOADED_DOC,
                importance=0.8,
            )
        )
        pool.add_memory(
            UnifiedMemoryEntry(
                id="s-003",
                content="java programming language",
                memory_type=MemoryType.DOCUMENT_CHUNK,
                source=MemorySource.UPLOADED_DOC,
                importance=0.3,
            )
        )
        results = pool.search("python programming", top_k=5)
        assert len(results) == 2
        assert results[0].final_score >= results[1].final_score

    def test_search_with_memory_type_filter(self):
        pool = UnifiedMemoryPool()
        pool.add_memory(
            UnifiedMemoryEntry(
                id="s-004",
                content="document about python",
                memory_type=MemoryType.DOCUMENT_CHUNK,
                source=MemorySource.UPLOADED_DOC,
            )
        )
        pool.add_memory(
            UnifiedMemoryEntry(
                id="s-005",
                content="user said python",
                memory_type=MemoryType.CONVERSATION_TURN,
                source=MemorySource.CONVERSATION,
                conversation_id="conv-001",
            )
        )
        results = pool.search(
            "python", top_k=10, memory_types=[MemoryType.DOCUMENT_CHUNK]
        )
        assert len(results) == 1
        assert results[0].entry.memory_type == MemoryType.DOCUMENT_CHUNK

    def test_search_with_conversation_id_filter(self):
        pool = UnifiedMemoryPool()
        pool.add_memory(
            UnifiedMemoryEntry(
                id="s-006",
                content="conv1 message about python",
                memory_type=MemoryType.CONVERSATION_TURN,
                source=MemorySource.CONVERSATION,
                conversation_id="conv-001",
            )
        )
        pool.add_memory(
            UnifiedMemoryEntry(
                id="s-007",
                content="conv2 message about python",
                memory_type=MemoryType.CONVERSATION_TURN,
                source=MemorySource.CONVERSATION,
                conversation_id="conv-002",
            )
        )
        pool.add_memory(
            UnifiedMemoryEntry(
                id="s-008",
                content="document about python",
                memory_type=MemoryType.DOCUMENT_CHUNK,
                source=MemorySource.UPLOADED_DOC,
            )
        )
        results = pool.search("python", top_k=10, conversation_id="conv-001")
        conv_count = sum(
            1 for r in results if r.entry.memory_type == MemoryType.CONVERSATION_TURN
        )
        assert conv_count == 1
        assert results[0].entry.conversation_id in ["conv-001", None]

    def test_search_top_k_limit(self):
        pool = UnifiedMemoryPool()
        for i in range(20):
            pool.add_memory(
                UnifiedMemoryEntry(
                    id=f"s-top-{i}",
                    content=f"memory item {i} with python",
                    memory_type=MemoryType.DOCUMENT_CHUNK,
                    source=MemorySource.UPLOADED_DOC,
                )
            )
        results = pool.search("python", top_k=5)
        assert len(results) == 5

    def test_search_updates_access_count(self):
        pool = UnifiedMemoryPool()
        entry = UnifiedMemoryEntry(
            id="s-009",
            content="access count test python",
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
        )
        pool.add_memory(entry)
        assert entry.access_count == 0

        pool.search("python", top_k=5)
        assert entry.access_count == 1

        pool.search("python", top_k=5)
        assert entry.access_count == 2

    def test_search_with_embedding(self):
        pool = UnifiedMemoryPool()
        embedding = [1.0, 0.5, 0.3]
        pool.add_memory(
            UnifiedMemoryEntry(
                id="s-010",
                content="embedding test",
                memory_type=MemoryType.DOCUMENT_CHUNK,
                source=MemorySource.UPLOADED_DOC,
                embedding=embedding,
            )
        )
        query_embedding = [1.0, 0.5, 0.3]
        results = pool.search("test", top_k=5, query_embedding=query_embedding)
        assert len(results) > 0
        assert results[0].semantic_score > 0

    def test_search_score_components(self):
        pool = UnifiedMemoryPool(
            semantic_weight=0.5,
            importance_weight=0.3,
            recency_weight=0.2,
        )
        entry = UnifiedMemoryEntry(
            id="s-011",
            content="python programming",
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
            importance=0.8,
        )
        pool.add_memory(entry)

        results = pool.search("python programming", top_k=1)
        assert len(results) == 1
        r = results[0]

        expected_final = (
            0.5 * r.semantic_score + 0.3 * r.importance_score + 0.2 * r.recency_score
        )
        assert r.final_score == pytest.approx(expected_final)
        assert 0 <= r.semantic_score <= 1
        assert 0 <= r.importance_score <= 1
        assert 0 <= r.recency_score <= 1
        assert 0 <= r.final_score <= 1


class TestShortTermMemory:
    """测试短期记忆管理"""

    def test_short_term_conversation_memory(self):
        pool = UnifiedMemoryPool(short_term_max_turns=5)
        conv_id = "conv-short-001"

        for i in range(10):
            pool.add_memory(
                UnifiedMemoryEntry(
                    id=f"st-{i}",
                    content=f"turn {i}",
                    memory_type=MemoryType.CONVERSATION_TURN,
                    source=MemorySource.CONVERSATION,
                    conversation_id=conv_id,
                )
            )

        short_term = pool.get_short_term_memories(conv_id)
        assert len(short_term) == 5

    def test_short_term_order_is_recent_first(self):
        pool = UnifiedMemoryPool(short_term_max_turns=3)
        conv_id = "conv-short-002"

        for i in range(3):
            pool.add_memory(
                UnifiedMemoryEntry(
                    id=f"st-order-{i}",
                    content=f"turn {i}",
                    memory_type=MemoryType.CONVERSATION_TURN,
                    source=MemorySource.CONVERSATION,
                    conversation_id=conv_id,
                )
            )

        short_term = pool.get_short_term_memories(conv_id)
        assert len(short_term) == 3
        assert short_term[0].content == "turn 2"

    def test_delete_conversation_memory_from_short_term(self):
        pool = UnifiedMemoryPool(short_term_max_turns=5)
        conv_id = "conv-short-003"

        pool.add_memory(
            UnifiedMemoryEntry(
                id="st-del-001",
                content="to delete",
                memory_type=MemoryType.CONVERSATION_TURN,
                source=MemorySource.CONVERSATION,
                conversation_id=conv_id,
            )
        )
        assert len(pool.get_short_term_memories(conv_id)) == 1

        pool.delete_memory("st-del-001")
        assert len(pool.get_short_term_memories(conv_id)) == 0


class TestMemoryPoolStats:
    """测试记忆池统计功能"""

    def test_stats_empty_pool(self):
        pool = UnifiedMemoryPool()
        stats = pool.get_memory_stats()
        assert isinstance(stats, MemoryPoolStats)
        assert stats.total_memories == 0
        assert stats.total_accesses == 0
        assert stats.avg_importance == 0.0

    def test_stats_by_type(self):
        pool = UnifiedMemoryPool()
        pool.add_memory(
            UnifiedMemoryEntry(
                id="st-doc-1",
                content="doc 1",
                memory_type=MemoryType.DOCUMENT_CHUNK,
                source=MemorySource.UPLOADED_DOC,
            )
        )
        pool.add_memory(
            UnifiedMemoryEntry(
                id="st-doc-2",
                content="doc 2",
                memory_type=MemoryType.DOCUMENT_CHUNK,
                source=MemorySource.UPLOADED_DOC,
            )
        )
        pool.add_memory(
            UnifiedMemoryEntry(
                id="st-fact-1",
                content="fact 1",
                memory_type=MemoryType.FACTOID,
                source=MemorySource.EXTERNAL_KG,
            )
        )

        stats = pool.get_memory_stats()
        assert stats.total_memories == 3
        assert stats.by_type.get("document_chunk") == 2
        assert stats.by_type.get("factoid") == 1

    def test_stats_by_source(self):
        pool = UnifiedMemoryPool()
        pool.add_memory(
            UnifiedMemoryEntry(
                id="st-src-1",
                content="uploaded",
                memory_type=MemoryType.DOCUMENT_CHUNK,
                source=MemorySource.UPLOADED_DOC,
            )
        )
        pool.add_memory(
            UnifiedMemoryEntry(
                id="st-src-2",
                content="crawled",
                memory_type=MemoryType.DOCUMENT_CHUNK,
                source=MemorySource.WEBCRAWL,
            )
        )

        stats = pool.get_memory_stats()
        assert stats.by_source.get("uploaded_doc") == 1
        assert stats.by_source.get("webcrawl") == 1

    def test_stats_avg_importance(self):
        pool = UnifiedMemoryPool()
        pool.add_memory(
            UnifiedMemoryEntry(
                id="st-imp-1",
                content="high",
                memory_type=MemoryType.FACTOID,
                source=MemorySource.EXTERNAL_KG,
                importance=0.9,
            )
        )
        pool.add_memory(
            UnifiedMemoryEntry(
                id="st-imp-2",
                content="low",
                memory_type=MemoryType.FACTOID,
                source=MemorySource.EXTERNAL_KG,
                importance=0.1,
            )
        )

        stats = pool.get_memory_stats()
        assert stats.avg_importance == pytest.approx(0.5)

    def test_stats_by_tier(self):
        pool = UnifiedMemoryPool(long_term_importance_threshold=0.7)
        pool.add_memory(
            UnifiedMemoryEntry(
                id="st-tier-1",
                content="long term fact",
                memory_type=MemoryType.FACTOID,
                source=MemorySource.EXTERNAL_KG,
                importance=0.9,
            )
        )
        pool.add_memory(
            UnifiedMemoryEntry(
                id="st-tier-2",
                content="medium term doc",
                memory_type=MemoryType.DOCUMENT_CHUNK,
                source=MemorySource.UPLOADED_DOC,
                importance=0.5,
            )
        )
        pool.add_memory(
            UnifiedMemoryEntry(
                id="st-tier-3",
                content="short term conv",
                memory_type=MemoryType.CONVERSATION_TURN,
                source=MemorySource.CONVERSATION,
                conversation_id="c1",
            )
        )

        stats = pool.get_memory_stats()
        assert stats.by_tier.get("long_term") == 1
        assert stats.by_tier.get("medium_term") == 1
        assert stats.by_tier.get("short_term") == 1


class TestPruneExpired:
    """测试过期记忆清理"""

    def test_prune_removes_old_medium_term(self):
        pool = UnifiedMemoryPool(medium_term_days=30, long_term_importance_threshold=0.7)

        old_entry = UnifiedMemoryEntry(
            id="prune-001",
            content="old memory",
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
            importance=0.5,
        )
        pool.add_memory(old_entry)
        old_entry.last_accessed = datetime.utcnow() - timedelta(days=60)

        new_entry = UnifiedMemoryEntry(
            id="prune-002",
            content="new memory",
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
            importance=0.5,
        )
        pool.add_memory(new_entry)

        pruned = pool.prune_expired()
        assert pruned == 1
        assert pool.get_memory_by_id("prune-001") is None
        assert pool.get_memory_by_id("prune-002") is not None

    def test_prune_preserves_long_term(self):
        pool = UnifiedMemoryPool(medium_term_days=30, long_term_importance_threshold=0.7)

        long_entry = UnifiedMemoryEntry(
            id="prune-003",
            content="important long term",
            memory_type=MemoryType.FACTOID,
            source=MemorySource.EXTERNAL_KG,
            importance=0.9,
        )
        pool.add_memory(long_entry)
        long_entry.last_accessed = datetime.utcnow() - timedelta(days=365)

        pruned = pool.prune_expired()
        assert pruned == 0
        assert pool.get_memory_by_id("prune-003") is not None

    def test_prune_preserves_high_importance(self):
        pool = UnifiedMemoryPool(medium_term_days=30, long_term_importance_threshold=0.7)

        high_imp_entry = UnifiedMemoryEntry(
            id="prune-004",
            content="high importance but medium tier",
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
            importance=0.8,
        )
        pool.add_memory(high_imp_entry)
        high_imp_entry.last_accessed = datetime.utcnow() - timedelta(days=60)

        pruned = pool.prune_expired()
        assert pruned == 0
        assert pool.get_memory_by_id("prune-004") is not None


class TestRecencyScore:
    """测试时效性评分"""

    def test_recency_score_decays_over_time(self):
        pool = UnifiedMemoryPool(time_decay_half_life_days=7.0)
        entry = UnifiedMemoryEntry(
            id="recency-001",
            content="recency test",
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
        )
        pool.add_memory(entry)

        now = datetime.utcnow()
        score_now = pool._compute_recency_score(entry, now)
        assert score_now == pytest.approx(1.0)

        entry.last_accessed = now - timedelta(days=7)
        score_7d = pool._compute_recency_score(entry, now)
        assert score_7d == pytest.approx(0.5, abs=0.01)

        entry.last_accessed = now - timedelta(days=14)
        score_14d = pool._compute_recency_score(entry, now)
        assert score_14d == pytest.approx(0.25, abs=0.01)

    def test_recency_score_within_range(self):
        pool = UnifiedMemoryPool()
        entry = UnifiedMemoryEntry(
            id="recency-002",
            content="range test",
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
        )
        pool.add_memory(entry)

        now = datetime.utcnow()
        for days in [0, 1, 7, 30, 365]:
            entry.last_accessed = now - timedelta(days=days)
            score = pool._compute_recency_score(entry, now)
            assert 0 <= score <= 1
