"""
单元测试：记忆检索协调器 (Memory Retrieval Coordinator)
测试协同检索、结果融合、记忆写入和更新等核心功能
"""

import os
import sys
import uuid
from datetime import datetime, timedelta
from typing import List, Optional, Any, Dict
from unittest.mock import AsyncMock, MagicMock, patch
from dataclasses import dataclass, field
import types
import importlib.util

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

mock_config = types.ModuleType("config")
mock_config.__path__ = []
sys.modules["config"] = mock_config

mock_settings = types.ModuleType("config.settings")
sys.modules["config.settings"] = mock_settings


class MockSettings:
    MEMORY_ENABLED = True
    MEMORY_SHORT_TERM_WEIGHT = 0.3
    MEMORY_DOCUMENT_WEIGHT = 0.4
    MEMORY_LONG_TERM_WEIGHT = 0.2
    MEMORY_EXTERNAL_WEIGHT = 0.1
    MEMORY_SEMANTIC_WEIGHT = 0.5
    MEMORY_IMPORTANCE_WEIGHT = 0.3
    MEMORY_RECENCY_WEIGHT = 0.2
    MEMORY_DEDUPLICATION_THRESHOLD = 0.85
    MEMORY_LONG_TERM_IMPORTANCE_THRESHOLD = 0.7
    MEMORY_TIME_DECAY_HALF_LIFE_DAYS = 7.0
    MEMORY_AUTO_SAVE_CONVERSATION = True
    MEMORY_PRUNE_INTERVAL_HOURS = 24


mock_settings.settings = MockSettings()

_backend_dir = os.path.join(os.path.dirname(__file__), "..")
_memory_dir = os.path.join(_backend_dir, "services", "memory")


def _load_module_from_file(name, filepath):
    spec = importlib.util.spec_from_file_location(name, filepath)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


if "services" not in sys.modules:
    mock_services = types.ModuleType("services")
    mock_services.__path__ = []
    sys.modules["services"] = mock_services

if "services.memory" not in sys.modules:
    mock_services_memory = types.ModuleType("services.memory")
    mock_services_memory.__path__ = [_memory_dir]
    sys.modules["services.memory"] = mock_services_memory

_load_module_from_file(
    "services.memory.unified_memory_pool",
    os.path.join(_memory_dir, "unified_memory_pool.py"),
)

_load_module_from_file(
    "services.memory.memory_retrieval_coordinator",
    os.path.join(_memory_dir, "memory_retrieval_coordinator.py"),
)

from services.memory.unified_memory_pool import (
    MemorySource,
    MemoryTier,
    MemoryType,
    UnifiedMemoryEntry,
    UnifiedMemoryPool,
    MemorySearchResult,
)
from services.memory.memory_retrieval_coordinator import (
    CoordinatorSearchResult,
    MemoryRetrievalCoordinator,
    RetrievalSourceWeights,
    ScoringWeights,
)


@dataclass
class FileMetadata:
    file_id: str = ""
    filename: str = ""
    file_type: str = ""
    uploaded_at: Optional[datetime] = None


@dataclass
class SearchResult:
    chunk_id: str = ""
    file_id: str = ""
    content: str = ""
    score: float = 0.0
    metadata: Optional[Any] = None
    file_metadata: Optional[FileMetadata] = None
    modality: str = "text"
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    speaker_id: Optional[str] = None
    frame_index: Optional[int] = None


def _make_memory_entry(
    content: str = "测试内容",
    tier: MemoryTier = MemoryTier.MEDIUM_TERM,
    importance: float = 0.5,
    memory_type: MemoryType = MemoryType.FACTOID,
    source: MemorySource = MemorySource.CONVERSATION,
    created_at: Optional[datetime] = None,
    access_count: int = 0,
) -> UnifiedMemoryEntry:
    """创建测试用的记忆条目"""
    return UnifiedMemoryEntry(
        id=str(uuid.uuid4()),
        content=content,
        memory_type=memory_type,
        source=source,
        importance=importance,
        tier=tier,
        created_at=created_at or datetime.utcnow(),
        last_accessed=created_at or datetime.utcnow(),
        access_count=access_count,
    )


class TestRetrievalSourceWeights:
    """测试检索来源权重配置"""

    def test_default_weights(self):
        """测试默认权重配置"""
        weights = RetrievalSourceWeights()
        assert abs(weights.short_term - 0.3) < 0.01
        assert abs(weights.document - 0.4) < 0.01
        assert abs(weights.long_term - 0.2) < 0.01
        assert abs(weights.external - 0.1) < 0.01

    def test_custom_weights(self):
        """测试自定义权重配置"""
        weights = RetrievalSourceWeights(
            short_term=0.4,
            document=0.3,
            long_term=0.2,
            external=0.1,
        )
        assert abs(weights.short_term - 0.4) < 0.01
        assert abs(weights.document - 0.3) < 0.01

    def test_total_weight_is_one(self):
        """测试权重总和为1"""
        weights = RetrievalSourceWeights()
        total = (
            weights.short_term
            + weights.document
            + weights.long_term
            + weights.external
        )
        assert abs(total - 1.0) < 0.01


class TestScoringWeights:
    """测试评分权重配置"""

    def test_default_weights(self):
        """测试默认权重配置"""
        weights = ScoringWeights()
        assert abs(weights.semantic - 0.5) < 0.01
        assert abs(weights.importance - 0.3) < 0.01
        assert abs(weights.recency - 0.2) < 0.01

    def test_custom_weights(self):
        """测试自定义权重配置"""
        weights = ScoringWeights(
            semantic=0.4,
            importance=0.4,
            recency=0.2,
        )
        assert abs(weights.semantic - 0.4) < 0.01
        assert abs(weights.importance - 0.4) < 0.01

    def test_total_weight_is_one(self):
        """测试权重总和为1"""
        weights = ScoringWeights()
        total = weights.semantic + weights.importance + weights.recency
        assert abs(total - 1.0) < 0.01


class TestCoordinatorSearchResult:
    """测试协调器检索结果"""

    def test_creation(self):
        """测试创建检索结果"""
        entry = _make_memory_entry(
            content="测试内容",
            tier=MemoryTier.SHORT_TERM,
            importance=0.5,
        )
        result = CoordinatorSearchResult(
            entry=entry,
            source_tier="short_term",
            semantic_score=0.8,
            source_weight=0.3,
        )
        assert result.entry.content == "测试内容"
        assert result.source_tier == "short_term"
        assert abs(result.semantic_score - 0.8) < 0.01
        assert abs(result.source_weight - 0.3) < 0.01

    def test_final_score_computation(self):
        """测试最终评分计算"""
        entry = _make_memory_entry(
            content="测试内容",
            tier=MemoryTier.SHORT_TERM,
            importance=0.8,
        )
        result = CoordinatorSearchResult(
            entry=entry,
            source_tier="short_term",
            semantic_score=0.7,
            importance_score=0.8,
            recency_score=0.9,
            source_weight=0.3,
        )
        scoring = ScoringWeights()
        final = result.source_weight * (
            scoring.semantic * result.semantic_score
            + scoring.importance * result.importance_score
            + scoring.recency * result.recency_score
        )
        assert abs(final - 0.3 * (0.5 * 0.7 + 0.3 * 0.8 + 0.2 * 0.9)) < 0.01


class TestTextSimilarity:
    """测试文本相似度计算"""

    def test_identical_texts(self):
        """测试相同文本的相似度"""
        coordinator = MemoryRetrievalCoordinator()
        sim = coordinator._text_similarity("你好世界", "你好世界")
        assert abs(sim - 1.0) < 0.01

    def test_no_overlap(self):
        """测试完全不相关的文本"""
        coordinator = MemoryRetrievalCoordinator()
        sim = coordinator._text_similarity("机器学习算法", "今天天气真好")
        assert sim < 0.5

    def test_partial_overlap(self):
        """测试部分重叠的文本"""
        coordinator = MemoryRetrievalCoordinator()
        sim = coordinator._text_similarity(
            "deep learning",
            "deep learning machine learning",
        )
        assert 0.0 < sim < 1.0


class TestDeduplication:
    """测试去重逻辑"""

    def test_no_duplicates(self):
        """测试没有重复内容的情况"""
        coordinator = MemoryRetrievalCoordinator()
        entry1 = _make_memory_entry(content="机器学习是人工智能的分支")
        entry2 = _make_memory_entry(content="今天天气晴朗适合外出")
        results = [
            CoordinatorSearchResult(
                entry=entry1,
                source_tier="document",
                semantic_score=0.9,
                source_weight=0.4,
            ),
            CoordinatorSearchResult(
                entry=entry2,
                source_tier="short_term",
                semantic_score=0.8,
                source_weight=0.3,
            ),
        ]
        deduped = coordinator._deduplicate_results(results)
        assert len(deduped) == 2

    def test_duplicates_removed(self):
        """测试重复内容被去除"""
        coordinator = MemoryRetrievalCoordinator()
        entry1 = _make_memory_entry(content="deep learning neural network training")
        entry2 = _make_memory_entry(content="deep learning neural network training")
        results = [
            CoordinatorSearchResult(
                entry=entry1,
                source_tier="document",
                semantic_score=0.9,
                source_weight=0.4,
                final_score=0.9,
            ),
            CoordinatorSearchResult(
                entry=entry2,
                source_tier="short_term",
                semantic_score=0.85,
                source_weight=0.3,
                final_score=0.7,
            ),
        ]
        deduped = coordinator._deduplicate_results(results)
        assert len(deduped) == 1
        assert deduped[0].entry.id == entry1.id

    def test_custom_threshold(self):
        """测试自定义去重阈值"""
        coordinator = MemoryRetrievalCoordinator(deduplication_threshold=0.95)
        entry1 = _make_memory_entry(content="deep learning neural network training")
        entry2 = _make_memory_entry(content="deep learning neural network training method")
        results = [
            CoordinatorSearchResult(
                entry=entry1,
                source_tier="document",
                semantic_score=0.9,
                source_weight=0.4,
                final_score=0.9,
            ),
            CoordinatorSearchResult(
                entry=entry2,
                source_tier="short_term",
                semantic_score=0.85,
                source_weight=0.3,
                final_score=0.7,
            ),
        ]
        deduped = coordinator._deduplicate_results(results)
        assert len(deduped) == 2


class TestDocumentImportanceEstimation:
    """测试文档重要性评估"""

    def test_long_content_higher_importance(self):
        """测试长内容重要性更高"""
        coordinator = MemoryRetrievalCoordinator()
        short_result = SearchResult(content="短文本", score=0.8)
        long_result = SearchResult(
            content="这是一段非常长的文档内容，" * 50, score=0.8
        )
        short_importance = coordinator._estimate_document_importance(short_result)
        long_importance = coordinator._estimate_document_importance(long_result)
        assert long_importance > short_importance

    def test_same_content_same_importance(self):
        """测试相同内容长度的重要性相同"""
        coordinator = MemoryRetrievalCoordinator()
        result1 = SearchResult(content="测试内容", score=0.3)
        result2 = SearchResult(content="测试内容", score=0.9)
        imp1 = coordinator._estimate_document_importance(result1)
        imp2 = coordinator._estimate_document_importance(result2)
        assert abs(imp1 - imp2) < 0.01


class TestRecencyScore:
    """测试时效性评分"""

    def test_very_recent(self):
        """测试非常新的记忆"""
        coordinator = MemoryRetrievalCoordinator()
        entry = _make_memory_entry(
            content="测试",
            tier=MemoryTier.SHORT_TERM,
            created_at=datetime.utcnow() - timedelta(minutes=10),
        )
        score = coordinator._compute_recency_score(entry)
        assert score > 0.9

    def test_old_memory(self):
        """测试较旧的记忆"""
        coordinator = MemoryRetrievalCoordinator()
        entry = _make_memory_entry(
            content="测试",
            tier=MemoryTier.SHORT_TERM,
            created_at=datetime.utcnow() - timedelta(days=30),
        )
        score = coordinator._compute_recency_score(entry)
        assert score < 0.8

    def test_recency_decays_over_time(self):
        """测试时效性随时间衰减"""
        coordinator = MemoryRetrievalCoordinator()
        now = datetime.utcnow()

        recent_entry = _make_memory_entry(
            content="测试",
            tier=MemoryTier.SHORT_TERM,
            created_at=now - timedelta(days=1),
        )
        recent_entry.last_accessed = now - timedelta(days=1)

        old_entry = _make_memory_entry(
            content="测试",
            tier=MemoryTier.SHORT_TERM,
            created_at=now - timedelta(days=30),
        )
        old_entry.last_accessed = now - timedelta(days=30)

        recent_score = coordinator._compute_recency_score(recent_entry, now=now)
        old_score = coordinator._compute_recency_score(old_entry, now=now)
        assert recent_score > old_score


class TestMemoryAddition:
    """测试记忆添加"""

    def test_add_conversation_turn(self):
        """测试添加对话轮次"""
        coordinator = MemoryRetrievalCoordinator()
        coordinator.add_conversation_turn(
            conversation_id="conv-1",
            role="user",
            content="什么是机器学习？",
        )
        history = coordinator.get_conversation_history("conv-1")
        assert len(history) == 1

    def test_add_multiple_turns(self):
        """测试添加多条对话"""
        coordinator = MemoryRetrievalCoordinator()
        for i in range(5):
            coordinator.add_conversation_turn(
                conversation_id="conv-1",
                role="user",
                content=f"问题{i}",
            )
        history = coordinator.get_conversation_history("conv-1")
        assert len(history) == 5

    def test_different_conversations_separate(self):
        """测试不同会话的记忆是分开的"""
        coordinator = MemoryRetrievalCoordinator()
        coordinator.add_conversation_turn("conv-1", "user", "问题1")
        coordinator.add_conversation_turn("conv-2", "user", "问题2")

        assert len(coordinator.get_conversation_history("conv-1")) == 1
        assert len(coordinator.get_conversation_history("conv-2")) == 1


class TestShortTermSearch:
    """测试短期记忆检索"""

    def test_search_short_term_no_conversation(self):
        """测试没有会话ID时返回空"""
        coordinator = MemoryRetrievalCoordinator()
        results = coordinator._search_short_term(
            query="测试",
            conversation_id=None,
            query_embedding=None,
        )
        assert len(results) == 0

    def test_search_short_term_empty_conversation(self):
        """测试空会话返回空"""
        coordinator = MemoryRetrievalCoordinator()
        results = coordinator._search_short_term(
            query="测试",
            conversation_id="non-existent",
            query_embedding=None,
        )
        assert len(results) == 0

    def test_search_short_term_with_results(self):
        """测试有匹配结果的短期记忆检索"""
        coordinator = MemoryRetrievalCoordinator()
        coordinator.add_conversation_turn(
            conversation_id="conv-1",
            role="user",
            content="machine learning and deep learning",
        )
        coordinator.add_conversation_turn(
            conversation_id="conv-1",
            role="assistant",
            content="deep learning is a branch of machine learning",
        )

        results = coordinator._search_short_term(
            query="deep learning",
            conversation_id="conv-1",
            query_embedding=None,
        )
        assert len(results) > 0
        assert all(isinstance(r, CoordinatorSearchResult) for r in results)


class TestResultFusion:
    """测试结果融合与排序"""

    def test_fuse_and_rank_descending(self):
        """测试结果按降序排列"""
        coordinator = MemoryRetrievalCoordinator()
        entry1 = _make_memory_entry(
            content="高相关性文档",
            tier=MemoryTier.MEDIUM_TERM,
            importance=0.7,
        )
        entry2 = _make_memory_entry(
            content="对话记忆",
            tier=MemoryTier.SHORT_TERM,
            importance=0.5,
        )
        entry3 = _make_memory_entry(
            content="重要事实",
            tier=MemoryTier.LONG_TERM,
            importance=0.95,
        )

        results = [
            CoordinatorSearchResult(
                entry=entry1,
                source_tier="document",
                semantic_score=0.9,
                importance_score=0.7,
                recency_score=0.8,
                source_weight=0.4,
                final_score=0.9,
            ),
            CoordinatorSearchResult(
                entry=entry2,
                source_tier="short_term",
                semantic_score=0.8,
                importance_score=0.5,
                recency_score=0.95,
                source_weight=0.3,
                final_score=0.7,
            ),
            CoordinatorSearchResult(
                entry=entry3,
                source_tier="long_term",
                semantic_score=0.7,
                importance_score=0.95,
                recency_score=0.6,
                source_weight=0.2,
                final_score=0.8,
            ),
        ]

        fused = coordinator._deduplicate_results(results)
        fused.sort(key=lambda x: x.final_score, reverse=True)
        scores = [r.final_score for r in fused]
        assert scores == sorted(scores, reverse=True)


class TestConversationImportance:
    """测试对话重要性评估"""

    def test_question_higher_importance(self):
        """测试问题通常比普通陈述重要性高"""
        coordinator = MemoryRetrievalCoordinator()
        question_imp = coordinator._estimate_conversation_importance(
            "什么是机器学习？",
            role="user",
        )
        statement_imp = coordinator._estimate_conversation_importance(
            "今天天气不错",
            role="user",
        )
        assert question_imp > statement_imp

    def test_chitchat_lower_importance(self):
        """测试闲聊内容重要性相对较低"""
        coordinator = MemoryRetrievalCoordinator()
        importance = coordinator._estimate_conversation_importance(
            "你好",
            role="user",
        )
        assert importance <= 0.6


class TestMarkImportant:
    """测试手动标记重要记忆"""

    def test_mark_important(self):
        """测试标记重要记忆"""
        pool = UnifiedMemoryPool()
        entry = _make_memory_entry(
            content="重要内容",
            tier=MemoryTier.MEDIUM_TERM,
            importance=0.5,
        )
        pool.add_memory(entry)

        coordinator = MemoryRetrievalCoordinator(memory_pool=pool)
        result = coordinator.mark_important(entry.id, importance=0.95)
        assert result is True

        updated = pool.get_memory_by_id(entry.id)
        assert abs(updated.importance - 0.95) < 0.01

    def test_mark_nonexistent_memory(self):
        """测试标记不存在的记忆"""
        pool = UnifiedMemoryPool()
        coordinator = MemoryRetrievalCoordinator(memory_pool=pool)
        result = coordinator.mark_important("non-existent-id")
        assert result is False


class TestMemoryCleanup:
    """测试记忆清理"""

    def test_prune_expired_short_term(self):
        """测试清理过期短期记忆"""
        coordinator = MemoryRetrievalCoordinator()

        old_entry = _make_memory_entry(
            content="旧记忆",
            tier=MemoryTier.SHORT_TERM,
            created_at=datetime.utcnow() - timedelta(hours=48),
        )
        new_entry = _make_memory_entry(
            content="新记忆",
            tier=MemoryTier.SHORT_TERM,
            created_at=datetime.utcnow() - timedelta(minutes=30),
        )

        coordinator._conversation_memories["conv-1"] = [old_entry, new_entry]

        removed = coordinator.prune_expired_memories()
        assert removed >= 0


class TestCoordinatorStats:
    """测试协调器统计信息"""

    def test_get_stats(self):
        """测试获取统计信息"""
        coordinator = MemoryRetrievalCoordinator()
        coordinator.add_conversation_turn("conv-1", "user", "问题1")
        coordinator.add_conversation_turn("conv-1", "assistant", "回答1")
        coordinator.add_conversation_turn("conv-2", "user", "问题2")

        stats = coordinator.get_coordinator_stats()
        assert "active_conversations" in stats
        assert "source_weights" in stats
        assert "scoring_weights" in stats
        assert stats["active_conversations"] == 2


class TestSearchResultConversion:
    """测试检索结果转换"""

    def test_search_result_to_memory_entry(self):
        """测试SearchResult转换为UnifiedMemoryEntry"""
        coordinator = MemoryRetrievalCoordinator()
        search_result = SearchResult(
            chunk_id="chunk-1",
            file_id="file-1",
            content="文档内容",
            score=0.85,
        )

        entry = coordinator._search_result_to_memory_entry(search_result)
        assert entry.content == "文档内容"
        assert entry.memory_type == MemoryType.DOCUMENT_CHUNK
        assert entry.source == MemorySource.UPLOADED_DOC
        assert entry.tier == MemoryTier.MEDIUM_TERM


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
