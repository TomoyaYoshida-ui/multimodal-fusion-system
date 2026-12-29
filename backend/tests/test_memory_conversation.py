"""
多轮对话记忆引用测试
测试记忆在多轮对话中的保存、检索、引用和重要性管理
"""

import os
import sys
import time
import uuid
import json
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from unittest.mock import AsyncMock, MagicMock, Mock, patch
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
    QA_EXTERNAL_SEARCH_ENABLED = False
    QA_EXTERNAL_SEARCH_TOP_K = 3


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
    MemoryPoolStats,
    MemorySearchResult,
    MemorySource,
    MemoryTier,
    MemoryType,
    UnifiedMemoryEntry,
    UnifiedMemoryPool,
    _cosine_similarity,
    _simple_text_overlap,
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


@dataclass
class MockQAResponse:
    answer: str = ""
    sources: List[Dict[str, Any]] = field(default_factory=list)
    memory_references: List[Dict[str, Any]] = field(default_factory=list)
    confidence: float = 0.0


SAMPLE_CONVERSATIONS = {
    "research_paper": [
        {"role": "user", "content": "什么是Transformer架构？"},
        {"role": "assistant", "content": "Transformer是一种基于自注意力机制的神经网络架构，由Vaswani等人在2017年提出。它主要由编码器和解码器组成，广泛应用于自然语言处理任务。"},
        {"role": "user", "content": "它的核心创新点是什么？"},
        {"role": "assistant", "content": "Transformer的核心创新点包括：1) 自注意力机制(Self-Attention)，允许模型在处理序列时关注所有位置；2) 多头注意力(Multi-Head Attention)，并行学习不同的表示子空间；3) 位置编码(Positional Encoding)，为序列添加位置信息；4) 残差连接和层归一化。"},
        {"role": "user", "content": "和RNN相比有什么优势？"},
        {"role": "assistant", "content": "相比RNN，Transformer的主要优势有：1) 并行计算能力强，训练速度更快；2) 长距离依赖建模能力更强；3) 可扩展性好，适合大规模数据和模型；4) 梯度消失问题更少。"},
        {"role": "user", "content": "BERT是基于Transformer的吗？"},
        {"role": "assistant", "content": "是的，BERT(Bidirectional Encoder Representations from Transformers)完全基于Transformer的编码器部分。它采用双向预训练的方式，在掩码语言模型和下一句预测任务上进行预训练。"},
        {"role": "user", "content": "请总结一下我们刚才讨论的内容"},
        {"role": "assistant", "content": "我们讨论了以下内容：1) Transformer架构的基本概念和组成；2) 其核心创新点包括自注意力、多头注意力、位置编码等；3) 相比RNN的优势；4) BERT与Transformer的关系。"},
    ],
    "knowledge_base": [
        {"role": "user", "content": "请介绍一下机器学习中的监督学习"},
        {"role": "assistant", "content": "监督学习是机器学习的一种范式，模型从有标签的训练数据中学习映射关系。常见算法包括线性回归、逻辑回归、决策树、SVM和神经网络等。"},
        {"role": "user", "content": "那无监督学习呢？"},
        {"role": "assistant", "content": "无监督学习从无标签数据中发现模式和结构。常见算法包括聚类(K-means、层次聚类)、降维(PCA、t-SNE)和关联规则挖掘等。"},
        {"role": "user", "content": "强化学习和这两者有什么区别？"},
        {"role": "assistant", "content": "强化学习通过与环境交互获得奖励来学习策略。与监督学习的区别是没有明确的标签，而是通过奖励信号；与无监督学习的区别是有明确的目标（最大化累积奖励）。"},
    ],
    "short_topic": [
        {"role": "user", "content": "今天天气怎么样？"},
        {"role": "assistant", "content": "今天天气晴朗，气温25度左右，适合外出。"},
        {"role": "user", "content": "那明天呢？"},
        {"role": "assistant", "content": "明天预计多云，气温略有下降，约22度。"},
    ],
}


def _make_memory_entry(
    content: str = "测试内容",
    tier: MemoryTier = MemoryTier.MEDIUM_TERM,
    importance: float = 0.5,
    memory_type: MemoryType = MemoryType.FACTOID,
    source: MemorySource = MemorySource.CONVERSATION,
    conversation_id: Optional[str] = None,
    created_at: Optional[datetime] = None,
    access_count: int = 0,
    embedding: Optional[List[float]] = None,
) -> UnifiedMemoryEntry:
    """创建测试用的记忆条目"""
    return UnifiedMemoryEntry(
        id=str(uuid.uuid4()),
        content=content,
        memory_type=memory_type,
        source=source,
        importance=importance,
        tier=tier,
        conversation_id=conversation_id,
        created_at=created_at or datetime.utcnow(),
        last_accessed=created_at or datetime.utcnow(),
        access_count=access_count,
        embedding=embedding,
        metadata={},
    )


def _build_conversation_memories(
    conversation_id: str,
    turns: List[Dict[str, str]],
) -> List[UnifiedMemoryEntry]:
    """构建对话记忆列表"""
    memories = []
    for turn in turns:
        importance = 0.5
        if "总结" in turn["content"] or "关键" in turn["content"]:
            importance = 0.8
        memories.append(
            _make_memory_entry(
                content=turn["content"],
                tier=MemoryTier.SHORT_TERM,
                importance=importance,
                memory_type=MemoryType.CONVERSATION_TURN,
                source=MemorySource.CONVERSATION,
                conversation_id=conversation_id,
            )
        )
    return memories


def _mock_search_service(
    results: Optional[List[SearchResult]] = None,
) -> MagicMock:
    """创建Mock的SearchService"""
    mock_service = MagicMock()
    mock_service.semantic_search = AsyncMock(return_value=results or [])
    return mock_service


def _mock_qa_service(
    answer_template: str = "基于记忆的回答：{memory_content}",
) -> MagicMock:
    """创建Mock的QAService"""
    mock_service = MagicMock()

    async def mock_answer(query: str, **kwargs):
        memories = kwargs.get("memories", [])
        memory_contents = [m.content if hasattr(m, "content") else str(m) for m in memories]
        answer = answer_template.format(memory_content="; ".join(memory_contents[:3]))
        return MockQAResponse(
            answer=answer,
            sources=[{"memory_index": i, "content": c} for i, c in enumerate(memory_contents[:3])],
            memory_references=[{"memory_id": getattr(m, "id", f"mem-{i}"), "content": c} for i, (m, c) in enumerate(zip(memories[:3], memory_contents[:3]))],
            confidence=0.85,
        )

    mock_service.answer_with_memory = mock_answer
    return mock_service


class TestSingleTurnMemory:
    """基础记忆功能测试：单轮对话记忆保存"""

    def test_single_user_turn_saved(self):
        """测试单轮用户对话记忆保存"""
        pool = UnifiedMemoryPool()
        conv_id = "conv-single-001"

        entry = _make_memory_entry(
            content="你好，我想了解Python编程",
            tier=MemoryTier.SHORT_TERM,
            memory_type=MemoryType.CONVERSATION_TURN,
            conversation_id=conv_id,
        )
        memory_id = pool.add_memory(entry)

        assert memory_id is not None
        assert pool.get_memory_by_id(memory_id) is not None
        stats = pool.get_memory_stats()
        assert stats.total_memories == 1
        assert stats.by_type.get("conversation_turn") == 1

    def test_single_assistant_turn_saved(self):
        """测试单轮助手对话记忆保存"""
        pool = UnifiedMemoryPool()
        conv_id = "conv-single-002"

        entry = _make_memory_entry(
            content="你好！我可以帮你解答Python编程相关的问题。",
            tier=MemoryTier.SHORT_TERM,
            importance=0.35,
            memory_type=MemoryType.CONVERSATION_TURN,
            conversation_id=conv_id,
        )
        memory_id = pool.add_memory(entry)

        retrieved = pool.get_memory_by_id(memory_id)
        assert retrieved is not None
        assert retrieved.memory_type == MemoryType.CONVERSATION_TURN
        assert retrieved.tier == MemoryTier.SHORT_TERM

    def test_single_turn_metadata(self):
        """测试单轮记忆元数据保存"""
        pool = UnifiedMemoryPool()
        conv_id = "conv-single-003"

        metadata = {"role": "user", "turn_index": 0, "timestamp": "2024-01-01T00:00:00"}
        entry = _make_memory_entry(
            content="测试元数据",
            tier=MemoryTier.SHORT_TERM,
            memory_type=MemoryType.CONVERSATION_TURN,
            conversation_id=conv_id,
        )
        entry.metadata = metadata
        memory_id = pool.add_memory(entry)

        retrieved = pool.get_memory_by_id(memory_id)
        assert retrieved.metadata["role"] == "user"
        assert retrieved.metadata["turn_index"] == 0
        assert retrieved.conversation_id == conv_id

    def test_single_turn_creates_timestamps(self):
        """测试单轮记忆创建时间戳"""
        pool = UnifiedMemoryPool()
        before = datetime.utcnow()

        entry = _make_memory_entry(
            content="时间戳测试",
            tier=MemoryTier.SHORT_TERM,
            memory_type=MemoryType.CONVERSATION_TURN,
            conversation_id="conv-ts-001",
        )
        memory_id = pool.add_memory(entry)
        after = datetime.utcnow()

        retrieved = pool.get_memory_by_id(memory_id)
        assert before <= retrieved.created_at <= after
        assert before <= retrieved.last_accessed <= after
        assert retrieved.access_count == 1


class TestMultiTurnMemory:
    """基础记忆功能测试：多轮对话记忆保存"""

    def test_multi_turn_all_saved(self):
        """测试多轮对话所有轮次都被保存"""
        pool = UnifiedMemoryPool()
        conv_id = "conv-multi-001"
        turns = SAMPLE_CONVERSATIONS["short_topic"]

        memory_ids = []
        for turn in turns:
            entry = _make_memory_entry(
                content=turn["content"],
                tier=MemoryTier.SHORT_TERM,
                importance=0.4,
                memory_type=MemoryType.CONVERSATION_TURN,
                conversation_id=conv_id,
            )
            entry.metadata["role"] = turn["role"]
            memory_id = pool.add_memory(entry)
            memory_ids.append(memory_id)

        assert len(memory_ids) == len(turns)
        stats = pool.get_memory_stats()
        assert stats.total_memories == len(turns)

    def test_multi_turn_conversation_scoped(self):
        """测试多轮记忆按会话隔离"""
        pool = UnifiedMemoryPool()
        conv1 = "conv-scope-001"
        conv2 = "conv-scope-002"

        for i in range(3):
            entry = _make_memory_entry(
                content=f"conv1 message {i}",
                tier=MemoryTier.SHORT_TERM,
                memory_type=MemoryType.CONVERSATION_TURN,
                conversation_id=conv1,
            )
            pool.add_memory(entry)

        for i in range(2):
            entry = _make_memory_entry(
                content=f"conv2 message {i}",
                tier=MemoryTier.SHORT_TERM,
                memory_type=MemoryType.CONVERSATION_TURN,
                conversation_id=conv2,
            )
            pool.add_memory(entry)

        results_conv1 = pool.search(
            "message", top_k=10, conversation_id=conv1, memory_types=[MemoryType.CONVERSATION_TURN]
        )
        results_conv2 = pool.search(
            "message", top_k=10, conversation_id=conv2, memory_types=[MemoryType.CONVERSATION_TURN]
        )

        assert len(results_conv1) == 3
        assert len(results_conv2) == 2

    def test_multi_turn_short_term_order(self):
        """测试多轮短期记忆按时间倒序排列"""
        pool = UnifiedMemoryPool(short_term_max_turns=10)
        conv_id = "conv-order-001"
        turns = SAMPLE_CONVERSATIONS["short_topic"]

        for turn in turns:
            entry = _make_memory_entry(
                content=turn["content"],
                tier=MemoryTier.SHORT_TERM,
                memory_type=MemoryType.CONVERSATION_TURN,
                conversation_id=conv_id,
            )
            pool.add_memory(entry)

        short_term = pool.get_short_term_memories(conv_id)
        assert len(short_term) == len(turns)
        assert short_term[0].content == turns[-1]["content"]
        assert short_term[-1].content == turns[0]["content"]

    def test_multi_turn_research_conversation(self):
        """测试完整研究对话的记忆保存"""
        pool = UnifiedMemoryPool(short_term_max_turns=20)
        conv_id = "conv-research-001"
        turns = SAMPLE_CONVERSATIONS["research_paper"]

        for turn in turns:
            entry = _make_memory_entry(
                content=turn["content"],
                tier=MemoryTier.SHORT_TERM,
                importance=0.5,
                memory_type=MemoryType.CONVERSATION_TURN,
                conversation_id=conv_id,
            )
            entry.metadata["role"] = turn["role"]
            pool.add_memory(entry)

        stats = pool.get_memory_stats()
        assert stats.total_memories == len(turns)
        assert stats.by_tier.get("short_term") == len(turns)

        short_term = pool.get_short_term_memories(conv_id)
        assert len(short_term) == len(turns)


class TestShortTermCapacity:
    """基础记忆功能测试：短期记忆容量限制"""

    def test_short_term_max_turns_enforced(self):
        """测试短期记忆最大轮数限制"""
        max_turns = 5
        pool = UnifiedMemoryPool(short_term_max_turns=max_turns)
        conv_id = "conv-cap-001"

        for i in range(10):
            entry = _make_memory_entry(
                content=f"message {i}",
                tier=MemoryTier.SHORT_TERM,
                memory_type=MemoryType.CONVERSATION_TURN,
                conversation_id=conv_id,
            )
            pool.add_memory(entry)

        short_term = pool.get_short_term_memories(conv_id)
        assert len(short_term) == max_turns

    def test_short_term_evicts_oldest(self):
        """测试短期记忆淘汰最旧的条目"""
        pool = UnifiedMemoryPool(short_term_max_turns=3)
        conv_id = "conv-evict-001"

        for i in range(5):
            entry = _make_memory_entry(
                content=f"message {i}",
                tier=MemoryTier.SHORT_TERM,
                memory_type=MemoryType.CONVERSATION_TURN,
                conversation_id=conv_id,
            )
            pool.add_memory(entry)

        short_term = pool.get_short_term_memories(conv_id)
        contents = [m.content for m in short_term]
        assert "message 4" in contents
        assert "message 3" in contents
        assert "message 2" in contents
        assert "message 0" not in contents
        assert "message 1" not in contents

    def test_short_term_per_conversation(self):
        """测试每个会话有独立的短期记忆容量"""
        pool = UnifiedMemoryPool(short_term_max_turns=3)
        conv1 = "conv-cap-1"
        conv2 = "conv-cap-2"

        for i in range(5):
            entry = _make_memory_entry(
                content=f"conv1 msg {i}",
                tier=MemoryTier.SHORT_TERM,
                memory_type=MemoryType.CONVERSATION_TURN,
                conversation_id=conv1,
            )
            pool.add_memory(entry)

        for i in range(2):
            entry = _make_memory_entry(
                content=f"conv2 msg {i}",
                tier=MemoryTier.SHORT_TERM,
                memory_type=MemoryType.CONVERSATION_TURN,
                conversation_id=conv2,
            )
            pool.add_memory(entry)

        assert len(pool.get_short_term_memories(conv1)) == 3
        assert len(pool.get_short_term_memories(conv2)) == 2

    def test_long_term_not_evicted_by_short_term(self):
        """测试长期记忆不受短期记忆容量限制影响"""
        pool = UnifiedMemoryPool(short_term_max_turns=3)
        conv_id = "conv-lt-cap-001"

        long_entry = _make_memory_entry(
            content="重要的长期记忆",
            tier=MemoryTier.LONG_TERM,
            importance=0.9,
            memory_type=MemoryType.FACTOID,
            conversation_id=conv_id,
        )
        long_id = pool.add_memory(long_entry)

        for i in range(5):
            entry = _make_memory_entry(
                content=f"short msg {i}",
                tier=MemoryTier.SHORT_TERM,
                memory_type=MemoryType.CONVERSATION_TURN,
                conversation_id=conv_id,
            )
            pool.add_memory(entry)

        assert pool.get_memory_by_id(long_id) is not None
        stats = pool.get_memory_stats()
        assert stats.by_tier.get("long_term") == 1


class TestMemoryExpiration:
    """基础记忆功能测试：记忆过期清理"""

    def test_prune_expired_medium_term(self):
        """测试中期记忆过期清理"""
        pool = UnifiedMemoryPool(
            medium_term_days=30,
            long_term_importance_threshold=0.7,
        )

        old_entry = _make_memory_entry(
            content="过期的中期记忆",
            tier=MemoryTier.MEDIUM_TERM,
            importance=0.5,
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
        )
        pool.add_memory(old_entry)
        old_entry.last_accessed = datetime.utcnow() - timedelta(days=60)

        new_entry = _make_memory_entry(
            content="新的中期记忆",
            tier=MemoryTier.MEDIUM_TERM,
            importance=0.5,
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
        )
        pool.add_memory(new_entry)

        pruned = pool.prune_expired()
        assert pruned == 1
        assert pool.get_memory_by_id(old_entry.id) is None
        assert pool.get_memory_by_id(new_entry.id) is not None

    def test_prune_preserves_long_term(self):
        """测试长期记忆不过期"""
        pool = UnifiedMemoryPool(
            medium_term_days=30,
            long_term_importance_threshold=0.7,
        )

        long_entry = _make_memory_entry(
            content="长期记忆不会过期",
            tier=MemoryTier.LONG_TERM,
            importance=0.9,
            memory_type=MemoryType.FACTOID,
            source=MemorySource.EXTERNAL_KG,
        )
        pool.add_memory(long_entry)
        long_entry.last_accessed = datetime.utcnow() - timedelta(days=365)

        pruned = pool.prune_expired()
        assert pruned == 0
        assert pool.get_memory_by_id(long_entry.id) is not None

    def test_prune_preserves_high_importance(self):
        """测试高重要性记忆即使过期也被保留"""
        pool = UnifiedMemoryPool(
            medium_term_days=30,
            long_term_importance_threshold=0.7,
        )

        high_imp_entry = _make_memory_entry(
            content="高重要性记忆",
            tier=MemoryTier.LONG_TERM,
            importance=0.85,
            memory_type=MemoryType.FACTOID,
            source=MemorySource.CONVERSATION,
        )
        pool.add_memory(high_imp_entry)
        high_imp_entry.last_accessed = datetime.utcnow() - timedelta(days=60)

        pruned = pool.prune_expired()
        assert pruned == 0
        assert pool.get_memory_by_id(high_imp_entry.id) is not None

    def test_prune_multiple_expired(self):
        """测试批量清理过期记忆"""
        pool = UnifiedMemoryPool(
            medium_term_days=30,
            long_term_importance_threshold=0.7,
        )

        for i in range(5):
            entry = _make_memory_entry(
                content=f"old doc {i}",
                tier=MemoryTier.MEDIUM_TERM,
                importance=0.4,
                memory_type=MemoryType.DOCUMENT_CHUNK,
                source=MemorySource.UPLOADED_DOC,
            )
            pool.add_memory(entry)
            entry.last_accessed = datetime.utcnow() - timedelta(days=60 + i)

        for i in range(3):
            entry = _make_memory_entry(
                content=f"new doc {i}",
                tier=MemoryTier.MEDIUM_TERM,
                importance=0.5,
                memory_type=MemoryType.DOCUMENT_CHUNK,
                source=MemorySource.UPLOADED_DOC,
            )
            pool.add_memory(entry)

        pruned = pool.prune_expired()
        assert pruned == 5
        stats = pool.get_memory_stats()
        assert stats.total_memories == 3

    def test_prune_empty_pool(self):
        """测试空记忆池的清理操作"""
        pool = UnifiedMemoryPool()
        pruned = pool.prune_expired()
        assert pruned == 0


class TestCurrentSessionRetrieval:
    """记忆检索测试：当前会话记忆检索"""

    def test_current_session_returns_own_memories(self):
        """测试当前会话检索返回本会话记忆"""
        pool = UnifiedMemoryPool()
        conv_id = "conv-curr-001"

        memories = _build_conversation_memories(conv_id, SAMPLE_CONVERSATIONS["short_topic"])
        for m in memories:
            pool.add_memory(m)

        results = pool.search(
            "天气",
            top_k=5,
            conversation_id=conv_id,
            memory_types=[MemoryType.CONVERSATION_TURN],
        )
        assert len(results) > 0
        for r in results:
            assert r.entry.conversation_id == conv_id

    def test_current_session_filters_other_conversations(self):
        """测试当前会话检索过滤其他会话记忆"""
        pool = UnifiedMemoryPool()
        conv1 = "conv-filt-001"
        conv2 = "conv-filt-002"

        for i in range(3):
            entry = _make_memory_entry(
                content=f"conv1 python topic {i}",
                tier=MemoryTier.SHORT_TERM,
                memory_type=MemoryType.CONVERSATION_TURN,
                conversation_id=conv1,
            )
            pool.add_memory(entry)

        for i in range(3):
            entry = _make_memory_entry(
                content=f"conv2 python topic {i}",
                tier=MemoryTier.SHORT_TERM,
                memory_type=MemoryType.CONVERSATION_TURN,
                conversation_id=conv2,
            )
            pool.add_memory(entry)

        results = pool.search(
            "python",
            top_k=10,
            conversation_id=conv1,
            memory_types=[MemoryType.CONVERSATION_TURN],
        )
        assert len(results) == 3
        for r in results:
            assert r.entry.conversation_id == conv1

    def test_current_session_with_documents(self):
        """测试当前会话检索同时返回文档记忆"""
        pool = UnifiedMemoryPool()
        conv_id = "conv-doc-001"

        doc_entry = _make_memory_entry(
            content="Python编程入门指南文档",
            tier=MemoryTier.MEDIUM_TERM,
            importance=0.5,
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
        )
        pool.add_memory(doc_entry)

        conv_entry = _make_memory_entry(
            content="我想学习Python编程",
            tier=MemoryTier.SHORT_TERM,
            memory_type=MemoryType.CONVERSATION_TURN,
            conversation_id=conv_id,
        )
        pool.add_memory(conv_entry)

        results = pool.search(
            "Python编程",
            top_k=10,
            conversation_id=conv_id,
        )

        conv_count = sum(1 for r in results if r.entry.memory_type == MemoryType.CONVERSATION_TURN)
        doc_count = sum(1 for r in results if r.entry.memory_type == MemoryType.DOCUMENT_CHUNK)
        assert conv_count >= 1
        assert doc_count >= 1

    def test_current_session_empty_history(self):
        """测试空会话的记忆检索"""
        pool = UnifiedMemoryPool()
        conv_id = "conv-empty-001"

        results = pool.search(
            "测试查询",
            top_k=5,
            conversation_id=conv_id,
            memory_types=[MemoryType.CONVERSATION_TURN],
        )
        assert len(results) == 0


class TestCrossSessionRetrieval:
    """记忆检索测试：跨会话记忆检索"""

    def test_cross_session_factoid_retrieval(self):
        """测试跨会话事实记忆检索"""
        pool = UnifiedMemoryPool()

        fact_entry = _make_memory_entry(
            content="Python是一种解释型、面向对象的编程语言",
            tier=MemoryTier.LONG_TERM,
            importance=0.8,
            memory_type=MemoryType.FACTOID,
            source=MemorySource.EXTERNAL_KG,
        )
        pool.add_memory(fact_entry)

        results = pool.search(
            "Python编程语言",
            top_k=5,
            memory_types=[MemoryType.FACTOID, MemoryType.USER_PREFERENCE],
        )
        assert len(results) > 0
        assert results[0].entry.memory_type == MemoryType.FACTOID

    def test_cross_session_excludes_other_conv_turns(self):
        """测试跨会话检索排除其他会话的对话轮次"""
        pool = UnifiedMemoryPool()
        other_conv = "conv-other-001"

        for i in range(3):
            entry = _make_memory_entry(
                content=f"other conv message about Python {i}",
                tier=MemoryTier.SHORT_TERM,
                memory_type=MemoryType.CONVERSATION_TURN,
                conversation_id=other_conv,
            )
            pool.add_memory(entry)

        fact_entry = _make_memory_entry(
            content="Python编程事实知识",
            tier=MemoryTier.LONG_TERM,
            importance=0.8,
            memory_type=MemoryType.FACTOID,
            source=MemorySource.CONVERSATION,
        )
        pool.add_memory(fact_entry)

        current_conv = "conv-current-001"
        results = pool.search(
            "Python",
            top_k=10,
            conversation_id=current_conv,
        )

        for r in results:
            if r.entry.memory_type == MemoryType.CONVERSATION_TURN:
                assert r.entry.conversation_id == current_conv

    def test_cross_session_user_preference(self):
        """测试跨会话用户偏好检索"""
        pool = UnifiedMemoryPool()

        pref_entry = _make_memory_entry(
            content="用户偏好使用Python语言，喜欢简洁的代码风格",
            tier=MemoryTier.LONG_TERM,
            importance=0.9,
            memory_type=MemoryType.USER_PREFERENCE,
            source=MemorySource.CONVERSATION,
        )
        pool.add_memory(pref_entry)

        results = pool.search(
            "用户偏好 编程语言",
            top_k=5,
            memory_types=[MemoryType.USER_PREFERENCE, MemoryType.FACTOID],
        )
        assert len(results) > 0
        assert results[0].entry.memory_type == MemoryType.USER_PREFERENCE

    def test_cross_session_summary_retrieval(self):
        """测试跨会话对话摘要检索"""
        pool = UnifiedMemoryPool()

        summary_entry = _make_memory_entry(
            content="上一次对话讨论了Transformer架构的核心概念，包括自注意力机制、多头注意力和位置编码",
            tier=MemoryTier.LONG_TERM,
            importance=0.8,
            memory_type=MemoryType.FACTOID,
            source=MemorySource.CONVERSATION,
        )
        summary_entry.metadata["is_conversation_summary"] = True
        summary_entry.metadata["source_conversation_id"] = "prev-conv-001"
        pool.add_memory(summary_entry)

        results = pool.search(
            "Transformer 自注意力",
            top_k=5,
            memory_types=[MemoryType.FACTOID],
        )
        assert len(results) > 0
        assert "Transformer" in results[0].entry.content


class TestMemoryDocumentMix:
    """记忆检索测试：记忆与文档混合检索"""

    def test_memory_and_document_both_returned(self):
        """测试记忆和文档结果都被返回"""
        pool = UnifiedMemoryPool()

        doc_entry = _make_memory_entry(
            content="机器学习监督学习文档：监督学习需要标注数据",
            tier=MemoryTier.MEDIUM_TERM,
            importance=0.5,
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
        )
        pool.add_memory(doc_entry)

        conv_entry = _make_memory_entry(
            content="用户询问监督学习的定义",
            tier=MemoryTier.SHORT_TERM,
            importance=0.4,
            memory_type=MemoryType.CONVERSATION_TURN,
            conversation_id="conv-mix-001",
        )
        pool.add_memory(conv_entry)

        fact_entry = _make_memory_entry(
            content="监督学习的常见算法包括SVM、决策树",
            tier=MemoryTier.LONG_TERM,
            importance=0.8,
            memory_type=MemoryType.FACTOID,
            source=MemorySource.EXTERNAL_KG,
        )
        pool.add_memory(fact_entry)

        results = pool.search("监督学习", top_k=10)
        types_found = set(r.entry.memory_type for r in results)
        assert MemoryType.DOCUMENT_CHUNK in types_found
        assert MemoryType.CONVERSATION_TURN in types_found
        assert MemoryType.FACTOID in types_found

    def test_mixed_results_sorted_by_score(self):
        """测试混合结果按综合评分排序"""
        pool = UnifiedMemoryPool(
            semantic_weight=0.5,
            importance_weight=0.3,
            recency_weight=0.2,
        )

        high_score_doc = _make_memory_entry(
            content="监督学习 机器学习 算法",
            tier=MemoryTier.MEDIUM_TERM,
            importance=0.9,
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
        )
        pool.add_memory(high_score_doc)

        low_score_conv = _make_memory_entry(
            content="随便聊聊",
            tier=MemoryTier.SHORT_TERM,
            importance=0.1,
            memory_type=MemoryType.CONVERSATION_TURN,
            conversation_id="conv-mix-002",
        )
        pool.add_memory(low_score_conv)

        results = pool.search("监督学习", top_k=10)
        assert len(results) >= 2
        assert results[0].final_score >= results[-1].final_score

    def test_mixed_search_with_conversation_context(self):
        """测试带会话上下文的混合检索"""
        pool = UnifiedMemoryPool()
        conv_id = "conv-mix-003"

        conv_memories = _build_conversation_memories(
            conv_id, SAMPLE_CONVERSATIONS["knowledge_base"]
        )
        for m in conv_memories:
            pool.add_memory(m)

        doc_entry = _make_memory_entry(
            content="机器学习算法大全：监督学习、无监督学习、强化学习",
            tier=MemoryTier.MEDIUM_TERM,
            importance=0.6,
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
        )
        pool.add_memory(doc_entry)

        results = pool.search(
            "机器学习 学习类型",
            top_k=10,
            conversation_id=conv_id,
        )
        assert len(results) > 1

    def test_deduplication_in_mixed_search(self):
        """测试混合检索中的去重效果（通过协调器测试）"""
        coordinator = MemoryRetrievalCoordinator(
            memory_pool=UnifiedMemoryPool(),
            source_weights=RetrievalSourceWeights(
                short_term=0.3, document=0.4, long_term=0.2, external=0.1
            ),
            deduplication_threshold=0.85,
        )

        pool = coordinator.memory_pool
        conv_id = "conv-dedup-001"

        content = "监督学习是机器学习的一种范式"
        entry1 = _make_memory_entry(
            content=content,
            tier=MemoryTier.SHORT_TERM,
            memory_type=MemoryType.CONVERSATION_TURN,
            conversation_id=conv_id,
        )
        pool.add_memory(entry1)

        entry2 = _make_memory_entry(
            content=content,
            tier=MemoryTier.MEDIUM_TERM,
            importance=0.5,
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
        )
        pool.add_memory(entry2)

        similarity = coordinator._text_similarity(entry1.content, entry2.content)
        assert similarity >= 0.85


class TestRetrievalRanking:
    """记忆检索测试：记忆检索排序正确性"""

    def test_higher_semantic_ranks_higher(self):
        """测试语义相似度高的排名靠前"""
        pool = UnifiedMemoryPool(
            semantic_weight=0.8,
            importance_weight=0.1,
            recency_weight=0.1,
        )

        high_match = _make_memory_entry(
            content="Python programming language beginner tutorial",
            tier=MemoryTier.MEDIUM_TERM,
            importance=0.5,
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
        )
        pool.add_memory(high_match)

        low_match = _make_memory_entry(
            content="Java enterprise application development framework",
            tier=MemoryTier.MEDIUM_TERM,
            importance=0.5,
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
        )
        pool.add_memory(low_match)

        results = pool.search("Python programming language", top_k=2)
        assert results[0].entry.content == high_match.content
        assert results[0].semantic_score > results[1].semantic_score

    def test_higher_importance_ranks_higher(self):
        """测试重要性高的排名靠前"""
        pool = UnifiedMemoryPool(
            semantic_weight=0.1,
            importance_weight=0.8,
            recency_weight=0.1,
        )

        high_imp = _make_memory_entry(
            content="重要知识：机器学习算法",
            tier=MemoryTier.LONG_TERM,
            importance=0.95,
            memory_type=MemoryType.FACTOID,
            source=MemorySource.EXTERNAL_KG,
        )
        pool.add_memory(high_imp)

        low_imp = _make_memory_entry(
            content="次要知识：机器学习历史",
            tier=MemoryTier.MEDIUM_TERM,
            importance=0.3,
            memory_type=MemoryType.FACTOID,
            source=MemorySource.EXTERNAL_KG,
        )
        pool.add_memory(low_imp)

        results = pool.search("机器学习知识", top_k=2)
        assert results[0].entry.importance > results[1].entry.importance

    def test_higher_recency_ranks_higher(self):
        """测试时效性高的排名靠前"""
        pool = UnifiedMemoryPool(
            semantic_weight=0.1,
            importance_weight=0.1,
            recency_weight=0.8,
            time_decay_half_life_days=1.0,
        )

        recent_entry = _make_memory_entry(
            content="最近的对话内容",
            tier=MemoryTier.SHORT_TERM,
            importance=0.5,
            memory_type=MemoryType.CONVERSATION_TURN,
            conversation_id="conv-recency-001",
        )
        pool.add_memory(recent_entry)

        old_entry = _make_memory_entry(
            content="很久以前的对话内容",
            tier=MemoryTier.SHORT_TERM,
            importance=0.5,
            memory_type=MemoryType.CONVERSATION_TURN,
            conversation_id="conv-recency-001",
        )
        pool.add_memory(old_entry)
        old_entry.last_accessed = datetime.utcnow() - timedelta(days=7)

        results = pool.search("对话内容", top_k=2)
        assert results[0].recency_score > results[1].recency_score

    def test_final_score_is_weighted_sum(self):
        """测试最终评分是加权和"""
        pool = UnifiedMemoryPool(
            semantic_weight=0.5,
            importance_weight=0.3,
            recency_weight=0.2,
        )

        entry = _make_memory_entry(
            content="加权和测试内容",
            tier=MemoryTier.MEDIUM_TERM,
            importance=0.7,
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
        )
        pool.add_memory(entry)

        results = pool.search("加权和测试", top_k=1)
        assert len(results) == 1
        r = results[0]

        expected = 0.5 * r.semantic_score + 0.3 * r.importance_score + 0.2 * r.recency_score
        assert r.final_score == pytest.approx(expected, abs=0.001)

    def test_top_k_limit_enforced(self):
        """测试top_k限制正确执行"""
        pool = UnifiedMemoryPool()

        for i in range(20):
            entry = _make_memory_entry(
                content=f"记忆条目 {i} 测试内容",
                tier=MemoryTier.MEDIUM_TERM,
                importance=0.5,
                memory_type=MemoryType.DOCUMENT_CHUNK,
                source=MemorySource.UPLOADED_DOC,
            )
            pool.add_memory(entry)

        results = pool.search("测试内容", top_k=5)
        assert len(results) == 5


class TestMemoryReferenceInAnswer:
    """记忆引用测试：答案中是否正确引用记忆内容"""

    def test_answer_contains_memory_content(self):
        """测试答案中包含记忆内容"""
        pool = UnifiedMemoryPool()
        conv_id = "conv-ref-001"

        memory_content = "Transformer的核心是自注意力机制"
        entry = _make_memory_entry(
            content=memory_content,
            tier=MemoryTier.SHORT_TERM,
            importance=0.6,
            memory_type=MemoryType.CONVERSATION_TURN,
            conversation_id=conv_id,
        )
        pool.add_memory(entry)

        results = pool.search("Transformer的核心是什么", top_k=3, conversation_id=conv_id)
        assert len(results) > 0
        assert "自注意力机制" in results[0].entry.content

    def test_multiple_memories_referenced(self):
        """测试多个记忆被引用"""
        pool = UnifiedMemoryPool()
        conv_id = "conv-ref-002"
        turns = SAMPLE_CONVERSATIONS["research_paper"]

        for turn in turns:
            entry = _make_memory_entry(
                content=turn["content"],
                tier=MemoryTier.SHORT_TERM,
                importance=0.5,
                memory_type=MemoryType.CONVERSATION_TURN,
                conversation_id=conv_id,
            )
            entry.metadata["role"] = turn["role"]
            pool.add_memory(entry)

        results = pool.search(
            "Transformer的创新点和BERT的关系",
            top_k=5,
            conversation_id=conv_id,
        )
        assert len(results) >= 2

    def test_memory_reference_with_sources(self):
        """测试记忆引用包含来源信息"""
        coordinator = MemoryRetrievalCoordinator(
            memory_pool=UnifiedMemoryPool(),
        )
        pool = coordinator.memory_pool
        conv_id = "conv-ref-003"

        memory_id = coordinator.add_conversation_turn(
            conversation_id=conv_id,
            role="assistant",
            content="Python是一种高级编程语言",
            importance=0.7,
        )

        entry = pool.get_memory_by_id(memory_id)
        assert entry is not None
        assert entry.source == MemorySource.CONVERSATION
        assert entry.metadata.get("role") == "assistant"

    def test_relevant_memory_ranked_first(self):
        """测试相关记忆排名第一"""
        pool = UnifiedMemoryPool(
            semantic_weight=0.7,
            importance_weight=0.2,
            recency_weight=0.1,
        )
        conv_id = "conv-ref-004"

        irrelevant = _make_memory_entry(
            content="今天天气真好 适合去公园散步",
            tier=MemoryTier.SHORT_TERM,
            importance=0.9,
            memory_type=MemoryType.CONVERSATION_TURN,
            conversation_id=conv_id,
        )
        pool.add_memory(irrelevant)

        relevant = _make_memory_entry(
            content="深度学习 神经网络 反向传播算法",
            tier=MemoryTier.SHORT_TERM,
            importance=0.5,
            memory_type=MemoryType.CONVERSATION_TURN,
            conversation_id=conv_id,
        )
        pool.add_memory(relevant)

        results = pool.search("深度学习 神经网络", top_k=5, conversation_id=conv_id)
        assert len(results) >= 2
        assert "神经网络" in results[0].entry.content


class TestMemoryReferenceAccuracy:
    """记忆引用测试：记忆引用的准确率"""

    def test_precision_at_k(self):
        """测试前k个结果的准确率"""
        pool = UnifiedMemoryPool()
        conv_id = "conv-prec-001"

        relevant_contents = [
            "Python列表推导式语法简洁高效",
            "Python装饰器可以增强函数功能",
            "Python生成器可以节省内存",
        ]
        irrelevant_contents = [
            "Java需要编译才能运行",
            "C++支持指针操作",
            "Rust强调内存安全",
        ]

        for content in relevant_contents:
            entry = _make_memory_entry(
                content=content,
                tier=MemoryTier.SHORT_TERM,
                importance=0.5,
                memory_type=MemoryType.CONVERSATION_TURN,
                conversation_id=conv_id,
            )
            pool.add_memory(entry)

        for content in irrelevant_contents:
            entry = _make_memory_entry(
                content=content,
                tier=MemoryTier.SHORT_TERM,
                importance=0.5,
                memory_type=MemoryType.CONVERSATION_TURN,
                conversation_id=conv_id,
            )
            pool.add_memory(entry)

        results = pool.search("Python语法特性", top_k=5, conversation_id=conv_id)
        top_k_contents = [r.entry.content for r in results]
        relevant_in_top = sum(1 for c in top_k_contents if "Python" in c)
        precision = relevant_in_top / len(top_k_contents) if top_k_contents else 0

        assert precision >= 0.4

    def test_recall_of_relevant_memories(self):
        """测试相关记忆的召回率"""
        pool = UnifiedMemoryPool()
        conv_id = "conv-recall-001"

        relevant_contents = [
            "机器学习监督学习需要标注数据",
            "机器学习无监督学习发现数据模式",
            "机器学习强化学习通过奖励学习",
        ]

        for content in relevant_contents:
            entry = _make_memory_entry(
                content=content,
                tier=MemoryTier.MEDIUM_TERM,
                importance=0.6,
                memory_type=MemoryType.DOCUMENT_CHUNK,
                source=MemorySource.UPLOADED_DOC,
            )
            pool.add_memory(entry)

        for i in range(10):
            entry = _make_memory_entry(
                content=f"无关文档 {i} 其他主题内容",
                tier=MemoryTier.MEDIUM_TERM,
                importance=0.5,
                memory_type=MemoryType.DOCUMENT_CHUNK,
                source=MemorySource.UPLOADED_DOC,
            )
            pool.add_memory(entry)

        results = pool.search("机器学习 学习方式", top_k=10)
        found_relevant = sum(
            1 for r in results if any(kw in r.entry.content for kw in ["监督", "无监督", "强化"])
        )

        recall = found_relevant / len(relevant_contents)
        assert recall >= 0.6

    def test_high_importance_memory_found(self):
        """测试高重要性记忆被正确检索"""
        pool = UnifiedMemoryPool(
            semantic_weight=0.4,
            importance_weight=0.4,
            recency_weight=0.2,
        )

        key_fact = _make_memory_entry(
            content="重要结论：深度学习需要大量训练数据",
            tier=MemoryTier.LONG_TERM,
            importance=0.95,
            memory_type=MemoryType.FACTOID,
            source=MemorySource.EXTERNAL_KG,
        )
        key_fact_id = pool.add_memory(key_fact)

        for i in range(20):
            entry = _make_memory_entry(
                content=f"普通知识 {i} 深度学习相关",
                tier=MemoryTier.MEDIUM_TERM,
                importance=0.4,
                memory_type=MemoryType.FACTOID,
                source=MemorySource.EXTERNAL_KG,
            )
            pool.add_memory(entry)

        results = pool.search("深度学习 训练数据", top_k=5)
        top_ids = [r.entry.id for r in results]
        assert key_fact_id in top_ids


class TestCoreferenceResolution:
    """记忆引用测试：多轮对话中的指代消解"""

    def test_pronoun_reference_it(self):
        """测试'它'的指代消解（通过上下文理解）"""
        pool = UnifiedMemoryPool()
        conv_id = "conv-coref-001"

        turns = [
            {"role": "user", "content": "什么是Transformer架构？"},
            {"role": "assistant", "content": "Transformer是一种基于自注意力的神经网络架构。"},
            {"role": "user", "content": "它的核心创新点是什么？"},
        ]

        for turn in turns:
            entry = _make_memory_entry(
                content=turn["content"],
                tier=MemoryTier.SHORT_TERM,
                importance=0.5,
                memory_type=MemoryType.CONVERSATION_TURN,
                conversation_id=conv_id,
            )
            entry.metadata["role"] = turn["role"]
            pool.add_memory(entry)

        short_term = pool.get_short_term_memories(conv_id)
        assert len(short_term) == 3

        context_content = " ".join([m.content for m in short_term])
        assert "Transformer" in context_content
        assert "它的核心创新点" in context_content

    def test_demonstrative_reference_this(self):
        """测试'这个'的指代消解"""
        pool = UnifiedMemoryPool()
        conv_id = "conv-coref-002"

        turns = [
            {"role": "user", "content": "请介绍BERT模型"},
            {"role": "assistant", "content": "BERT是基于Transformer编码器的预训练语言模型。"},
            {"role": "user", "content": "这个模型的预训练任务是什么？"},
        ]

        for turn in turns:
            entry = _make_memory_entry(
                content=turn["content"],
                tier=MemoryTier.SHORT_TERM,
                importance=0.5,
                memory_type=MemoryType.CONVERSATION_TURN,
                conversation_id=conv_id,
            )
            pool.add_memory(entry)

        short_term = pool.get_short_term_memories(conv_id)
        context = " ".join([m.content for m in short_term])

        assert "BERT" in context
        assert "Transformer" in context
        assert "这个模型" in context

    def test_multi_entity_reference(self):
        """测试多实体情况下的指代（通过短期记忆上下文）"""
        pool = UnifiedMemoryPool()
        conv_id = "conv-coref-003"

        turns = SAMPLE_CONVERSATIONS["research_paper"][:6]

        for turn in turns:
            entry = _make_memory_entry(
                content=turn["content"],
                tier=MemoryTier.SHORT_TERM,
                importance=0.5,
                memory_type=MemoryType.CONVERSATION_TURN,
                conversation_id=conv_id,
            )
            pool.add_memory(entry)

        short_term = pool.get_short_term_memories(conv_id)
        context = " ".join([m.content for m in short_term])

        assert "Transformer" in context
        assert "RNN" in context

    def test_anaphora_in_long_conversation(self):
        """测试长对话中的指代消解（记忆提供完整上下文）"""
        pool = UnifiedMemoryPool(short_term_max_turns=20)
        conv_id = "conv-coref-004"

        turns = SAMPLE_CONVERSATIONS["research_paper"]

        for turn in turns:
            entry = _make_memory_entry(
                content=turn["content"],
                tier=MemoryTier.SHORT_TERM,
                importance=0.5,
                memory_type=MemoryType.CONVERSATION_TURN,
                conversation_id=conv_id,
            )
            pool.add_memory(entry)

        short_term = pool.get_short_term_memories(conv_id)
        assert len(short_term) == len(turns)

        full_context = " ".join([m.content for m in reversed(short_term)])
        assert "Transformer" in full_context
        assert "BERT" in full_context
        assert "总结" in full_context


class TestTemporalWeight:
    """记忆引用测试：记忆内容的时效性权重"""

    def test_recent_memory_has_higher_score(self):
        """测试近期记忆时效性分数更高"""
        pool = UnifiedMemoryPool(
            time_decay_half_life_days=7.0,
        )

        recent = _make_memory_entry(
            content="最近讨论的话题",
            tier=MemoryTier.MEDIUM_TERM,
            importance=0.5,
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
        )
        pool.add_memory(recent)

        old = _make_memory_entry(
            content="很久以前讨论的话题",
            tier=MemoryTier.MEDIUM_TERM,
            importance=0.5,
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
        )
        pool.add_memory(old)
        old.last_accessed = datetime.utcnow() - timedelta(days=14)

        now = datetime.utcnow()
        recent_score = pool._compute_recency_score(recent, now)
        old_score = pool._compute_recency_score(old, now)

        assert recent_score > old_score
        assert recent_score == pytest.approx(1.0)

    def test_half_life_decay(self):
        """测试半衰期衰减"""
        pool = UnifiedMemoryPool(time_decay_half_life_days=7.0)

        entry = _make_memory_entry(
            content="半衰期测试",
            tier=MemoryTier.MEDIUM_TERM,
            importance=0.5,
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
        )
        pool.add_memory(entry)

        now = datetime.utcnow()

        entry.last_accessed = now
        score_now = pool._compute_recency_score(entry, now)
        assert score_now == pytest.approx(1.0)

        entry.last_accessed = now - timedelta(days=7)
        score_7d = pool._compute_recency_score(entry, now)
        assert score_7d == pytest.approx(0.5, abs=0.01)

        entry.last_accessed = now - timedelta(days=14)
        score_14d = pool._compute_recency_score(entry, now)
        assert score_14d == pytest.approx(0.25, abs=0.01)

    def test_temporal_weight_affects_ranking(self):
        """测试时效性权重影响排序"""
        pool = UnifiedMemoryPool(
            semantic_weight=0.2,
            importance_weight=0.2,
            recency_weight=0.6,
            time_decay_half_life_days=1.0,
        )
        conv_id = "conv-temporal-001"

        old_relevant = _make_memory_entry(
            content="完全匹配的旧内容",
            tier=MemoryTier.SHORT_TERM,
            importance=0.5,
            memory_type=MemoryType.CONVERSATION_TURN,
            conversation_id=conv_id,
        )
        pool.add_memory(old_relevant)
        old_relevant.last_accessed = datetime.utcnow() - timedelta(days=7)

        recent_less_relevant = _make_memory_entry(
            content="部分匹配的新内容",
            tier=MemoryTier.SHORT_TERM,
            importance=0.5,
            memory_type=MemoryType.CONVERSATION_TURN,
            conversation_id=conv_id,
        )
        pool.add_memory(recent_less_relevant)

        results = pool.search("匹配内容", top_k=2, conversation_id=conv_id)
        assert results[0].recency_score > results[1].recency_score

    def test_recency_score_bounds(self):
        """测试时效性分数在[0,1]范围内"""
        pool = UnifiedMemoryPool()

        entry = _make_memory_entry(
            content="范围测试",
            tier=MemoryTier.MEDIUM_TERM,
            importance=0.5,
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
        )
        pool.add_memory(entry)

        now = datetime.utcnow()
        for days in [0, 1, 7, 30, 365, 1000]:
            entry.last_accessed = now - timedelta(days=days)
            score = pool._compute_recency_score(entry, now)
            assert 0.0 <= score <= 1.0


class TestAutoPromotion:
    """重要性测试：重要记忆的自动晋升"""

    def test_high_importance_auto_promotes(self):
        """测试高重要性记忆自动晋升为长期记忆"""
        coordinator = MemoryRetrievalCoordinator(
            memory_pool=UnifiedMemoryPool(long_term_importance_threshold=0.7),
        )
        conv_id = "conv-auto-001"

        memory_id = coordinator.add_conversation_turn(
            conversation_id=conv_id,
            role="assistant",
            content="重要结论：这是关键的总结内容，请记住这些要点",
            importance=0.85,
        )

        entry = coordinator.memory_pool.get_memory_by_id(memory_id)
        assert entry is not None
        assert entry.tier == MemoryTier.LONG_TERM

    def test_medium_importance_stays_short_term(self):
        """测试中等重要性记忆保持短期"""
        coordinator = MemoryRetrievalCoordinator(
            memory_pool=UnifiedMemoryPool(long_term_importance_threshold=0.7),
        )
        conv_id = "conv-auto-002"

        memory_id = coordinator.add_conversation_turn(
            conversation_id=conv_id,
            role="user",
            content="普通的对话内容",
            importance=0.4,
        )

        entry = coordinator.memory_pool.get_memory_by_id(memory_id)
        assert entry is not None
        assert entry.tier == MemoryTier.SHORT_TERM

    def test_threshold_boundary_promotion(self):
        """测试阈值边界的晋升行为"""
        pool = UnifiedMemoryPool(long_term_importance_threshold=0.7)

        below = _make_memory_entry(
            content="刚好低于阈值",
            tier=MemoryTier.SHORT_TERM,
            importance=0.69,
            memory_type=MemoryType.CONVERSATION_TURN,
            conversation_id="conv-boundary-001",
        )
        pool.add_memory(below)
        assert below.tier == MemoryTier.SHORT_TERM

        at_threshold = _make_memory_entry(
            content="刚好等于阈值",
            tier=MemoryTier.MEDIUM_TERM,
            importance=0.7,
            memory_type=MemoryType.FACTOID,
            source=MemorySource.EXTERNAL_KG,
        )
        pool.add_memory(at_threshold)
        assert at_threshold.tier == MemoryTier.LONG_TERM

    def test_promotion_via_importance_update(self):
        """测试通过更新重要性触发晋升"""
        pool = UnifiedMemoryPool(long_term_importance_threshold=0.7)

        entry = _make_memory_entry(
            content="初始中等重要性",
            tier=MemoryTier.MEDIUM_TERM,
            importance=0.5,
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
        )
        mem_id = pool.add_memory(entry)
        assert entry.tier == MemoryTier.MEDIUM_TERM

        pool.update_importance(mem_id, 0.8)
        assert entry.tier == MemoryTier.LONG_TERM


class TestFrequentAccessPromotion:
    """重要性测试：频繁访问的记忆重要性提升"""

    def test_access_count_increments(self):
        """测试访问计数递增"""
        pool = UnifiedMemoryPool()

        entry = _make_memory_entry(
            content="访问计数测试",
            tier=MemoryTier.MEDIUM_TERM,
            importance=0.5,
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
        )
        mem_id = pool.add_memory(entry)
        assert entry.access_count == 0

        for i in range(1, 6):
            pool.get_memory_by_id(mem_id)
            assert entry.access_count == i

    def test_frequent_access_increases_importance(self):
        """测试频繁访问提升重要性（每5次访问提升）"""
        coordinator = MemoryRetrievalCoordinator(
            memory_pool=UnifiedMemoryPool(),
        )
        pool = coordinator.memory_pool

        entry = _make_memory_entry(
            content="频繁访问的记忆",
            tier=MemoryTier.MEDIUM_TERM,
            importance=0.5,
            memory_type=MemoryType.FACTOID,
            source=MemorySource.EXTERNAL_KG,
        )
        mem_id = pool.add_memory(entry)
        initial_importance = entry.importance

        for i in range(10):
            coordinator._record_memory_access(mem_id)

        assert entry.importance > initial_importance
        assert entry.access_count >= 10

    def test_search_triggers_access_record(self):
        """测试检索操作触发访问记录"""
        pool = UnifiedMemoryPool()

        entry = _make_memory_entry(
            content="搜索访问测试",
            tier=MemoryTier.MEDIUM_TERM,
            importance=0.5,
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
        )
        pool.add_memory(entry)
        initial_count = entry.access_count

        pool.search("搜索访问测试", top_k=5)
        assert entry.access_count > initial_count

    def test_importance_cap_at_max(self):
        """测试重要性有上限"""
        coordinator = MemoryRetrievalCoordinator(
            memory_pool=UnifiedMemoryPool(),
        )
        pool = coordinator.memory_pool

        entry = _make_memory_entry(
            content="上限测试",
            tier=MemoryTier.LONG_TERM,
            importance=0.98,
            memory_type=MemoryType.FACTOID,
            source=MemorySource.EXTERNAL_KG,
        )
        mem_id = pool.add_memory(entry)

        for _ in range(50):
            coordinator._record_memory_access(mem_id)

        assert entry.importance <= 1.0


class TestManualMarkImportant:
    """重要性测试：手动标注重要记忆"""

    def test_mark_important_increases_importance(self):
        """测试手动标注提升重要性"""
        coordinator = MemoryRetrievalCoordinator(
            memory_pool=UnifiedMemoryPool(),
        )
        conv_id = "conv-manual-001"

        memory_id = coordinator.add_conversation_turn(
            conversation_id=conv_id,
            role="user",
            content="这个信息很重要请记住",
            importance=0.4,
        )

        entry = coordinator.memory_pool.get_memory_by_id(memory_id)
        initial_imp = entry.importance

        result = coordinator.mark_important(memory_id, importance=0.9)
        assert result is True
        assert entry.importance == pytest.approx(0.9)
        assert entry.importance > initial_imp

    def test_mark_important_promotes_tier(self):
        """测试手动标注触发记忆层级晋升"""
        coordinator = MemoryRetrievalCoordinator(
            memory_pool=UnifiedMemoryPool(long_term_importance_threshold=0.7),
        )
        conv_id = "conv-manual-002"

        memory_id = coordinator.add_conversation_turn(
            conversation_id=conv_id,
            role="assistant",
            content="普通的回答内容",
            importance=0.4,
        )

        entry = coordinator.memory_pool.get_memory_by_id(memory_id)
        assert entry.tier == MemoryTier.SHORT_TERM

        coordinator.mark_important(memory_id, importance=0.85)
        assert entry.tier == MemoryTier.LONG_TERM

    def test_mark_important_nonexistent_memory(self):
        """测试标注不存在的记忆返回False"""
        coordinator = MemoryRetrievalCoordinator()

        result = coordinator.mark_important("nonexistent-id", importance=0.9)
        assert result is False

    def test_mark_important_clamps_value(self):
        """测试重要性值被限制在有效范围"""
        coordinator = MemoryRetrievalCoordinator(
            memory_pool=UnifiedMemoryPool(),
        )
        conv_id = "conv-manual-003"

        memory_id = coordinator.add_conversation_turn(
            conversation_id=conv_id,
            role="user",
            content="测试内容",
            importance=0.5,
        )

        coordinator.mark_important(memory_id, importance=1.5)
        entry = coordinator.memory_pool.get_memory_by_id(memory_id)
        assert entry.importance <= 1.0

        coordinator.mark_important(memory_id, importance=-0.5)
        entry = coordinator.memory_pool.get_memory_by_id(memory_id)
        assert entry.importance >= 0.0


class TestLongTermMemoryPreservation:
    """重要性测试：长期记忆的保存"""

    def test_long_term_survives_prune(self):
        """测试长期记忆在清理中存活"""
        pool = UnifiedMemoryPool(
            medium_term_days=30,
            long_term_importance_threshold=0.7,
        )

        long_mem = _make_memory_entry(
            content="长期保存的重要知识",
            tier=MemoryTier.LONG_TERM,
            importance=0.9,
            memory_type=MemoryType.FACTOID,
            source=MemorySource.EXTERNAL_KG,
        )
        long_id = pool.add_memory(long_mem)
        long_mem.last_accessed = datetime.utcnow() - timedelta(days=365)

        medium_mem = _make_memory_entry(
            content="中期记忆会过期",
            tier=MemoryTier.MEDIUM_TERM,
            importance=0.5,
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
        )
        pool.add_memory(medium_mem)
        medium_mem.last_accessed = datetime.utcnow() - timedelta(days=60)

        pruned = pool.prune_expired()
        assert pruned >= 1
        assert pool.get_memory_by_id(long_id) is not None

    def test_conversation_summary_saved_as_long_term(self):
        """测试对话摘要保存为长期记忆"""
        coordinator = MemoryRetrievalCoordinator(
            memory_pool=UnifiedMemoryPool(),
        )
        conv_id = "conv-summary-001"

        summary_id = coordinator.save_conversation_summary(
            conversation_id=conv_id,
            summary="本次对话讨论了机器学习的三种主要范式",
            key_points=["监督学习", "无监督学习", "强化学习"],
        )

        entry = coordinator.memory_pool.get_memory_by_id(summary_id)
        assert entry is not None
        assert entry.tier == MemoryTier.LONG_TERM
        assert entry.memory_type == MemoryType.FACTOID
        assert entry.importance >= 0.7

    def test_long_term_memory_retrievable(self):
        """测试长期记忆可以被检索到"""
        pool = UnifiedMemoryPool()

        long_mem = _make_memory_entry(
            content="长期记忆关键信息：爱因斯坦提出相对论",
            tier=MemoryTier.LONG_TERM,
            importance=0.9,
            memory_type=MemoryType.FACTOID,
            source=MemorySource.EXTERNAL_KG,
        )
        pool.add_memory(long_mem)

        results = pool.search(
            "爱因斯坦 相对论",
            top_k=5,
            memory_types=[MemoryType.FACTOID, MemoryType.USER_PREFERENCE],
        )
        assert len(results) > 0
        assert results[0].entry.tier == MemoryTier.LONG_TERM

    def test_long_term_count_accumulates(self):
        """测试长期记忆数量累积"""
        pool = UnifiedMemoryPool(long_term_importance_threshold=0.7)

        for i in range(10):
            entry = _make_memory_entry(
                content=f"重要知识点 {i}",
                tier=MemoryTier.LONG_TERM,
                importance=0.8 + i * 0.01,
                memory_type=MemoryType.FACTOID,
                source=MemorySource.EXTERNAL_KG,
            )
            pool.add_memory(entry)

        stats = pool.get_memory_stats()
        assert stats.by_tier.get("long_term", 0) == 10
        assert stats.avg_importance >= 0.8


class TestFullConversationFlow:
    """集成测试：完整的多轮对话流程"""

    def test_5_turn_conversation_flow(self):
        """测试5轮对话的完整流程"""
        coordinator = MemoryRetrievalCoordinator(
            memory_pool=UnifiedMemoryPool(short_term_max_turns=20),
        )
        conv_id = "conv-flow-001"
        turns = SAMPLE_CONVERSATIONS["short_topic"]

        memory_ids = []
        for turn in turns:
            mem_id = coordinator.add_conversation_turn(
                conversation_id=conv_id,
                role=turn["role"],
                content=turn["content"],
            )
            memory_ids.append(mem_id)

        assert len(memory_ids) == len(turns)

        history = coordinator.get_conversation_history(conv_id)
        assert len(history) == len(turns)

    def test_10_turn_research_conversation(self):
        """测试10轮研究对话的完整流程"""
        coordinator = MemoryRetrievalCoordinator(
            memory_pool=UnifiedMemoryPool(short_term_max_turns=20),
        )
        conv_id = "conv-flow-002"
        turns = SAMPLE_CONVERSATIONS["research_paper"]

        for turn in turns:
            coordinator.add_conversation_turn(
                conversation_id=conv_id,
                role=turn["role"],
                content=turn["content"],
            )

        history = coordinator.get_conversation_history(conv_id)
        assert len(history) == len(turns)

        stats = coordinator.memory_pool.get_memory_stats()
        assert stats.by_tier.get("short_term", 0) + stats.by_tier.get("long_term", 0) == len(turns)

    def test_conversation_summary_after_dialogue(self):
        """测试对话结束后保存摘要"""
        coordinator = MemoryRetrievalCoordinator(
            memory_pool=UnifiedMemoryPool(),
        )
        conv_id = "conv-flow-003"
        turns = SAMPLE_CONVERSATIONS["knowledge_base"]

        for turn in turns:
            coordinator.add_conversation_turn(
                conversation_id=conv_id,
                role=turn["role"],
                content=turn["content"],
            )

        summary_id = coordinator.save_conversation_summary(
            conversation_id=conv_id,
            summary="对话介绍了三种机器学习范式",
            key_points=["监督学习", "无监督学习", "强化学习"],
        )

        stats = coordinator.memory_pool.get_memory_stats()
        assert stats.by_tier.get("long_term", 0) >= 1

        summary_entry = coordinator.memory_pool.get_memory_by_id(summary_id)
        assert summary_entry is not None
        assert summary_entry.tier == MemoryTier.LONG_TERM

    def test_multi_conversation_isolation(self):
        """测试多个会话之间的隔离性"""
        coordinator = MemoryRetrievalCoordinator(
            memory_pool=UnifiedMemoryPool(short_term_max_turns=10),
        )

        conv1 = "conv-flow-004"
        conv2 = "conv-flow-005"

        for turn in SAMPLE_CONVERSATIONS["short_topic"]:
            coordinator.add_conversation_turn(
                conversation_id=conv1,
                role=turn["role"],
                content=turn["content"],
            )

        for turn in SAMPLE_CONVERSATIONS["knowledge_base"]:
            coordinator.add_conversation_turn(
                conversation_id=conv2,
                role=turn["role"],
                content=turn["content"],
            )

        history1 = coordinator.get_conversation_history(conv1)
        history2 = coordinator.get_conversation_history(conv2)

        assert len(history1) == len(SAMPLE_CONVERSATIONS["short_topic"])
        assert len(history2) == len(SAMPLE_CONVERSATIONS["knowledge_base"])

        contents1 = set(m.content for m in history1)
        contents2 = set(m.content for m in history2)
        assert contents1.isdisjoint(contents2)


class TestQASystemMemoryIntegration:
    """集成测试：问答系统中记忆的实际应用"""

    def test_qa_with_memory_context(self):
        """测试QA系统使用记忆上下文"""
        mock_qa = _mock_qa_service("基于记忆回答：{memory_content}")
        pool = UnifiedMemoryPool()
        conv_id = "conv-qa-001"

        entry = _make_memory_entry(
            content="Transformer的核心是自注意力机制",
            tier=MemoryTier.SHORT_TERM,
            importance=0.6,
            memory_type=MemoryType.CONVERSATION_TURN,
            conversation_id=conv_id,
        )
        pool.add_memory(entry)

        results = pool.search(
            "Transformer的核心",
            top_k=3,
            conversation_id=conv_id,
        )

        assert len(results) > 0
        memories = [r.entry for r in results]
        assert any("自注意力" in m.content for m in memories)

    def test_qa_memory_improves_context(self):
        """测试记忆为QA提供更多上下文"""
        pool = UnifiedMemoryPool()
        conv_id = "conv-qa-002"
        turns = SAMPLE_CONVERSATIONS["research_paper"][:4]

        for turn in turns:
            entry = _make_memory_entry(
                content=turn["content"],
                tier=MemoryTier.SHORT_TERM,
                importance=0.5,
                memory_type=MemoryType.CONVERSATION_TURN,
                conversation_id=conv_id,
            )
            pool.add_memory(entry)

        results = pool.search(
            "自注意力机制 多头注意力",
            top_k=5,
            conversation_id=conv_id,
        )

        assert len(results) >= 2
        context = " ".join(r.entry.content for r in results)
        assert "自注意力" in context or "注意力" in context

    def test_qa_with_document_and_memory(self):
        """测试QA同时使用文档和对话记忆"""
        pool = UnifiedMemoryPool()
        conv_id = "conv-qa-003"

        doc_entry = _make_memory_entry(
            content="文档：BERT是Bidirectional Encoder Representations from Transformers的缩写",
            tier=MemoryTier.MEDIUM_TERM,
            importance=0.6,
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
        )
        pool.add_memory(doc_entry)

        conv_entry = _make_memory_entry(
            content="用户询问BERT的全称",
            tier=MemoryTier.SHORT_TERM,
            importance=0.4,
            memory_type=MemoryType.CONVERSATION_TURN,
            conversation_id=conv_id,
        )
        pool.add_memory(conv_entry)

        results = pool.search("BERT 全称", top_k=5, conversation_id=conv_id)
        assert len(results) >= 2
        types_found = set(r.entry.memory_type for r in results)
        assert MemoryType.DOCUMENT_CHUNK in types_found
        assert MemoryType.CONVERSATION_TURN in types_found

    def test_memory_reference_tracking(self):
        """测试记忆引用追踪"""
        coordinator = MemoryRetrievalCoordinator(
            memory_pool=UnifiedMemoryPool(),
        )
        conv_id = "conv-qa-004"

        mem_id = coordinator.add_conversation_turn(
            conversation_id=conv_id,
            role="assistant",
            content="Python是一种流行的编程语言",
            importance=0.6,
        )

        for _ in range(3):
            coordinator.memory_pool.search(
                "Python编程语言",
                top_k=5,
                conversation_id=conv_id,
            )

        entry = coordinator.memory_pool.get_memory_by_id(mem_id)
        assert entry.access_count >= 3


class TestMemoryQualityImprovement:
    """集成测试：记忆对答案质量的提升效果"""

    def test_memory_provides_conversation_context(self):
        """测试记忆提供对话上下文"""
        pool = UnifiedMemoryPool()
        conv_id = "conv-quality-001"

        first_turn = _make_memory_entry(
            content="用户问：什么是机器学习？",
            tier=MemoryTier.SHORT_TERM,
            importance=0.4,
            memory_type=MemoryType.CONVERSATION_TURN,
            conversation_id=conv_id,
        )
        pool.add_memory(first_turn)

        second_turn = _make_memory_entry(
            content="助手回答：机器学习是人工智能的一个分支...",
            tier=MemoryTier.SHORT_TERM,
            importance=0.5,
            memory_type=MemoryType.CONVERSATION_TURN,
            conversation_id=conv_id,
        )
        pool.add_memory(second_turn)

        third_turn = _make_memory_entry(
            content="用户问：它有哪些类型？",
            tier=MemoryTier.SHORT_TERM,
            importance=0.4,
            memory_type=MemoryType.CONVERSATION_TURN,
            conversation_id=conv_id,
        )
        pool.add_memory(third_turn)

        history = pool.get_short_term_memories(conv_id)
        full_context = " ".join(m.content for m in reversed(history))

        assert "机器学习" in full_context
        assert "它有哪些类型" in full_context

    def test_memory_enables_followup_questions(self):
        """测试记忆支持追问"""
        pool = UnifiedMemoryPool(short_term_max_turns=10)
        conv_id = "conv-quality-002"
        turns = SAMPLE_CONVERSATIONS["research_paper"][:6]

        for turn in turns:
            entry = _make_memory_entry(
                content=turn["content"],
                tier=MemoryTier.SHORT_TERM,
                importance=0.5,
                memory_type=MemoryType.CONVERSATION_TURN,
                conversation_id=conv_id,
            )
            pool.add_memory(entry)

        results = pool.search(
            "RNN 优势",
            top_k=5,
            conversation_id=conv_id,
        )

        assert len(results) > 0
        found_rnn = any("RNN" in r.entry.content for r in results)
        assert found_rnn

    def test_summary_captures_key_points(self):
        """测试摘要捕获关键点"""
        coordinator = MemoryRetrievalCoordinator(
            memory_pool=UnifiedMemoryPool(),
        )
        conv_id = "conv-quality-003"

        key_points = ["监督学习", "无监督学习", "强化学习"]
        summary_id = coordinator.save_conversation_summary(
            conversation_id=conv_id,
            summary="讨论了三种机器学习范式",
            key_points=key_points,
        )

        summary = coordinator.memory_pool.get_memory_by_id(summary_id)
        assert summary is not None
        assert summary.metadata.get("key_points") == key_points
        assert all(kp in summary.content for kp in key_points)

    def test_memory_improves_search_relevance(self):
        """测试记忆提升搜索相关性"""
        pool = UnifiedMemoryPool(
            semantic_weight=0.6,
            importance_weight=0.2,
            recency_weight=0.2,
        )
        conv_id = "conv-quality-004"

        generic_doc = _make_memory_entry(
            content="编程技术概览文档",
            tier=MemoryTier.MEDIUM_TERM,
            importance=0.5,
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
        )
        pool.add_memory(generic_doc)

        context_entry = _make_memory_entry(
            content="用户正在学习Python编程的列表推导式和装饰器",
            tier=MemoryTier.SHORT_TERM,
            importance=0.6,
            memory_type=MemoryType.CONVERSATION_TURN,
            conversation_id=conv_id,
        )
        pool.add_memory(context_entry)

        results = pool.search("Python编程", top_k=5, conversation_id=conv_id)
        top_content = results[0].entry.content

        assert "Python" in top_content


class TestMemoryRetrievalPerformance:
    """集成测试：记忆与检索融合的性能"""

    def test_coordinator_initialization_time(self):
        """测试协调器初始化时间"""
        start = time.time()
        coordinator = MemoryRetrievalCoordinator(
            memory_pool=UnifiedMemoryPool(),
        )
        elapsed = time.time() - start
        assert elapsed < 1.0

    def test_search_with_small_memory_pool(self):
        """测试小记忆池的检索速度"""
        pool = UnifiedMemoryPool()

        for i in range(50):
            entry = _make_memory_entry(
                content=f"记忆条目 {i} 机器学习 深度学习 神经网络",
                tier=MemoryTier.MEDIUM_TERM,
                importance=0.5,
                memory_type=MemoryType.DOCUMENT_CHUNK,
                source=MemorySource.UPLOADED_DOC,
            )
            pool.add_memory(entry)

        start = time.time()
        results = pool.search("机器学习 深度学习", top_k=10)
        elapsed = time.time() - start

        assert len(results) == 10
        assert elapsed < 1.0

    def test_add_conversation_turn_performance(self):
        """测试添加对话轮次的性能"""
        coordinator = MemoryRetrievalCoordinator(
            memory_pool=UnifiedMemoryPool(),
        )
        conv_id = "conv-perf-001"

        start = time.time()
        for i in range(20):
            coordinator.add_conversation_turn(
                conversation_id=conv_id,
                role="user" if i % 2 == 0 else "assistant",
                content=f"对话内容第 {i} 轮，包含一些关键词用于检索测试",
            )
        elapsed = time.time() - start

        assert elapsed < 2.0
        stats = coordinator.memory_pool.get_memory_stats()
        assert stats.total_memories == 20


class TestEmptyConversation:
    """边界情况测试：空会话测试"""

    def test_empty_conversation_history(self):
        """测试空会话历史"""
        coordinator = MemoryRetrievalCoordinator(
            memory_pool=UnifiedMemoryPool(),
        )
        history = coordinator.get_conversation_history("empty-conv-001")
        assert len(history) == 0

    def test_empty_conversation_search(self):
        """测试空会话的搜索"""
        pool = UnifiedMemoryPool()
        results = pool.search(
            "测试查询",
            top_k=10,
            conversation_id="empty-conv-002",
            memory_types=[MemoryType.CONVERSATION_TURN],
        )
        assert len(results) == 0

    def test_empty_memory_pool_search(self):
        """测试空记忆池的搜索"""
        pool = UnifiedMemoryPool()
        results = pool.search("测试", top_k=10)
        assert len(results) == 0

    def test_empty_query_returns_empty(self):
        """测试空查询返回空结果"""
        coordinator = MemoryRetrievalCoordinator(
            memory_pool=UnifiedMemoryPool(),
        )
        import asyncio

        async def test_empty():
            return await coordinator.unified_search(
                query="",
                conversation_id="empty-query-001",
                top_k=10,
            )

        results = asyncio.run(test_empty())
        assert len(results) == 0


class TestVeryLongConversation:
    """边界情况测试：超长对话测试"""

    def test_very_long_short_term_eviction(self):
        """测试超长对话的短期记忆淘汰"""
        max_turns = 20
        pool = UnifiedMemoryPool(short_term_max_turns=max_turns)
        conv_id = "conv-long-001"

        for i in range(100):
            entry = _make_memory_entry(
                content=f"超长对话第 {i} 轮内容",
                tier=MemoryTier.SHORT_TERM,
                importance=0.4,
                memory_type=MemoryType.CONVERSATION_TURN,
                conversation_id=conv_id,
            )
            pool.add_memory(entry)

        short_term = pool.get_short_term_memories(conv_id)
        assert len(short_term) == max_turns
        assert short_term[0].content == "超长对话第 99 轮内容"

    def test_large_conversation_search(self):
        """测试大量记忆下的搜索"""
        pool = UnifiedMemoryPool(short_term_max_turns=200)
        conv_id = "conv-long-002"

        for i in range(100):
            entry = _make_memory_entry(
                content=f"对话 {i}：机器学习 深度学习 Python 编程",
                tier=MemoryTier.SHORT_TERM,
                importance=0.5,
                memory_type=MemoryType.CONVERSATION_TURN,
                conversation_id=conv_id,
            )
            pool.add_memory(entry)

        results = pool.search("机器学习 Python", top_k=10, conversation_id=conv_id)
        assert len(results) == 10

    def test_very_long_content_memory(self):
        """测试超长内容的记忆保存"""
        pool = UnifiedMemoryPool()
        long_content = "长文本内容 " * 1000

        entry = _make_memory_entry(
            content=long_content,
            tier=MemoryTier.MEDIUM_TERM,
            importance=0.5,
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
        )
        mem_id = pool.add_memory(entry)

        retrieved = pool.get_memory_by_id(mem_id)
        assert retrieved is not None
        assert len(retrieved.content) == len(long_content)


class TestDuplicateMemory:
    """边界情况测试：重复内容记忆去重"""

    def test_duplicate_content_similarity(self):
        """测试重复内容的相似度计算"""
        coordinator = MemoryRetrievalCoordinator()

        text1 = "机器学习是人工智能的一个分支"
        text2 = "机器学习是人工智能的一个分支"
        similarity = coordinator._text_similarity(text1, text2)
        assert similarity == pytest.approx(1.0)

    def test_partial_duplicate_similarity(self):
        """测试部分重复的相似度"""
        coordinator = MemoryRetrievalCoordinator()

        text1 = "机器学习 监督学习 无监督学习"
        text2 = "机器学习 深度学习 强化学习"
        similarity = coordinator._text_similarity(text1, text2)
        assert 0.0 < similarity < 1.0

    def test_deduplication_removes_duplicates(self):
        """测试去重功能移除重复结果"""
        coordinator = MemoryRetrievalCoordinator(
            memory_pool=UnifiedMemoryPool(),
            deduplication_threshold=0.85,
        )

        result1 = CoordinatorSearchResult(
            entry=_make_memory_entry(
                content="完全相同的内容测试",
                tier=MemoryTier.SHORT_TERM,
                importance=0.6,
                memory_type=MemoryType.CONVERSATION_TURN,
                conversation_id="conv-dup-001",
            ),
            source_tier="short_term",
            semantic_score=0.9,
            importance_score=0.6,
            recency_score=0.8,
            source_weight=0.3,
            final_score=0.7,
        )

        result2 = CoordinatorSearchResult(
            entry=_make_memory_entry(
                content="完全相同的内容测试",
                tier=MemoryTier.MEDIUM_TERM,
                importance=0.5,
                memory_type=MemoryType.DOCUMENT_CHUNK,
                source=MemorySource.UPLOADED_DOC,
            ),
            source_tier="document",
            semantic_score=0.85,
            importance_score=0.5,
            recency_score=0.5,
            source_weight=0.4,
            final_score=0.6,
        )

        deduplicated = coordinator._deduplicate_results([result1, result2])
        assert len(deduplicated) == 1

    def test_deduplication_preserves_higher_score(self):
        """测试去重保留评分更高的结果"""
        coordinator = MemoryRetrievalCoordinator(
            memory_pool=UnifiedMemoryPool(),
            deduplication_threshold=0.85,
        )

        low_score = CoordinatorSearchResult(
            entry=_make_memory_entry(
                content="相同内容",
                tier=MemoryTier.SHORT_TERM,
                importance=0.3,
                memory_type=MemoryType.CONVERSATION_TURN,
                conversation_id="conv-dup-002",
            ),
            source_tier="short_term",
            final_score=0.4,
        )

        high_score = CoordinatorSearchResult(
            entry=_make_memory_entry(
                content="相同内容",
                tier=MemoryTier.LONG_TERM,
                importance=0.9,
                memory_type=MemoryType.FACTOID,
                source=MemorySource.EXTERNAL_KG,
            ),
            source_tier="long_term",
            final_score=0.8,
        )

        deduplicated = coordinator._deduplicate_results([low_score, high_score])
        assert len(deduplicated) == 1
        assert deduplicated[0].final_score == pytest.approx(0.8)

    def test_different_content_not_deduplicated(self):
        """测试不同内容不会被去重"""
        coordinator = MemoryRetrievalCoordinator(
            memory_pool=UnifiedMemoryPool(),
            deduplication_threshold=0.85,
        )

        result1 = CoordinatorSearchResult(
            entry=_make_memory_entry(
                content="机器学习相关内容",
                tier=MemoryTier.MEDIUM_TERM,
                importance=0.5,
                memory_type=MemoryType.DOCUMENT_CHUNK,
                source=MemorySource.UPLOADED_DOC,
            ),
            source_tier="document",
            final_score=0.6,
        )

        result2 = CoordinatorSearchResult(
            entry=_make_memory_entry(
                content="深度学习神经网络内容",
                tier=MemoryTier.MEDIUM_TERM,
                importance=0.5,
                memory_type=MemoryType.DOCUMENT_CHUNK,
                source=MemorySource.UPLOADED_DOC,
            ),
            source_tier="document",
            final_score=0.55,
        )

        deduplicated = coordinator._deduplicate_results([result1, result2])
        assert len(deduplicated) == 2


class TestInvalidInput:
    """边界情况测试：异常输入处理"""

    def test_none_memory_id_delete(self):
        """测试删除不存在的记忆"""
        pool = UnifiedMemoryPool()
        result = pool.delete_memory("nonexistent-id")
        assert result is False

    def test_none_memory_id_update(self):
        """测试更新不存在的记忆"""
        pool = UnifiedMemoryPool()
        result = pool.update_importance("nonexistent-id", 0.9)
        assert result is False

    def test_negative_importance_clamped(self):
        """测试负重要性被限制"""
        pool = UnifiedMemoryPool()
        entry = _make_memory_entry(
            content="测试",
            tier=MemoryTier.MEDIUM_TERM,
            importance=0.5,
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
        )
        mem_id = pool.add_memory(entry)

        pool.update_importance(mem_id, -0.5)
        assert entry.importance >= 0.0

    def test_excessive_importance_clamped(self):
        """测试超范围重要性被限制"""
        pool = UnifiedMemoryPool()
        entry = _make_memory_entry(
            content="测试",
            tier=MemoryTier.MEDIUM_TERM,
            importance=0.5,
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
        )
        mem_id = pool.add_memory(entry)

        pool.update_importance(mem_id, 2.0)
        assert entry.importance <= 1.0

    def test_empty_content_memory(self):
        """测试空内容记忆"""
        pool = UnifiedMemoryPool()
        entry = _make_memory_entry(
            content="",
            tier=MemoryTier.MEDIUM_TERM,
            importance=0.5,
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
        )
        mem_id = pool.add_memory(entry)

        retrieved = pool.get_memory_by_id(mem_id)
        assert retrieved is not None
        assert retrieved.content == ""

    def test_very_small_top_k(self):
        """测试top_k为0的情况"""
        pool = UnifiedMemoryPool()
        entry = _make_memory_entry(
            content="测试内容",
            tier=MemoryTier.MEDIUM_TERM,
            importance=0.5,
            memory_type=MemoryType.DOCUMENT_CHUNK,
            source=MemorySource.UPLOADED_DOC,
        )
        pool.add_memory(entry)

        results = pool.search("测试", top_k=0)
        assert len(results) == 0

    def test_large_top_k(self):
        """测试top_k大于记忆总数的情况"""
        pool = UnifiedMemoryPool()
        for i in range(5):
            entry = _make_memory_entry(
                content=f"记忆 {i}",
                tier=MemoryTier.MEDIUM_TERM,
                importance=0.5,
                memory_type=MemoryType.DOCUMENT_CHUNK,
                source=MemorySource.UPLOADED_DOC,
            )
            pool.add_memory(entry)

        results = pool.search("记忆", top_k=100)
        assert len(results) == 5


class TestPerformanceBenchmarks:
    """性能测试"""

    def test_10_turn_conversation_retrieval_time(self):
        """测试10轮对话的记忆检索耗时"""
        pool = UnifiedMemoryPool(short_term_max_turns=20)
        conv_id = "perf-conv-10"

        turns = SAMPLE_CONVERSATIONS["research_paper"]
        for turn in turns:
            entry = _make_memory_entry(
                content=turn["content"],
                tier=MemoryTier.SHORT_TERM,
                importance=0.5,
                memory_type=MemoryType.CONVERSATION_TURN,
                conversation_id=conv_id,
            )
            pool.add_memory(entry)

        iterations = 100
        start = time.time()
        for _ in range(iterations):
            pool.search(
                "Transformer 自注意力",
                top_k=5,
                conversation_id=conv_id,
            )
        elapsed = time.time() - start
        avg_time = elapsed / iterations

        assert avg_time < 0.1

    def test_100_memories_retrieval_time(self):
        """测试100条记忆的检索性能"""
        pool = UnifiedMemoryPool()

        topics = ["机器学习", "深度学习", "自然语言处理", "计算机视觉", "强化学习"]
        for i in range(100):
            topic = topics[i % len(topics)]
            entry = _make_memory_entry(
                content=f"{topic} 相关知识点 {i} 包含重要概念和应用场景",
                tier=MemoryTier.MEDIUM_TERM,
                importance=0.4 + (i % 10) * 0.05,
                memory_type=MemoryType.DOCUMENT_CHUNK,
                source=MemorySource.UPLOADED_DOC,
            )
            pool.add_memory(entry)

        iterations = 50
        start = time.time()
        for _ in range(iterations):
            pool.search("机器学习 深度学习", top_k=10)
        elapsed = time.time() - start
        avg_time = elapsed / iterations

        assert avg_time < 0.1

    def test_memory_write_performance(self):
        """测试记忆写入性能"""
        pool = UnifiedMemoryPool()

        count = 100
        start = time.time()
        for i in range(count):
            entry = _make_memory_entry(
                content=f"写入性能测试记忆 {i} 机器学习 深度学习",
                tier=MemoryTier.MEDIUM_TERM,
                importance=0.5,
                memory_type=MemoryType.DOCUMENT_CHUNK,
                source=MemorySource.UPLOADED_DOC,
            )
            pool.add_memory(entry)
        elapsed = time.time() - start

        avg_write_time = elapsed / count
        assert avg_write_time < 0.01

        stats = pool.get_memory_stats()
        assert stats.total_memories == count

    def test_batch_add_performance(self):
        """测试批量添加记忆性能"""
        pool = UnifiedMemoryPool()

        entries = []
        for i in range(100):
            entries.append(
                _make_memory_entry(
                    content=f"批量记忆 {i} 测试内容",
                    tier=MemoryTier.MEDIUM_TERM,
                    importance=0.5,
                    memory_type=MemoryType.DOCUMENT_CHUNK,
                    source=MemorySource.UPLOADED_DOC,
                )
            )

        start = time.time()
        ids = pool.add_memories(entries)
        elapsed = time.time() - start

        assert len(ids) == 100
        assert elapsed < 1.0

    def test_prune_performance(self):
        """测试过期清理性能"""
        pool = UnifiedMemoryPool(medium_term_days=30)

        for i in range(200):
            entry = _make_memory_entry(
                content=f"待清理记忆 {i}",
                tier=MemoryTier.MEDIUM_TERM,
                importance=0.4,
                memory_type=MemoryType.DOCUMENT_CHUNK,
                source=MemorySource.UPLOADED_DOC,
            )
            pool.add_memory(entry)
            if i < 100:
                entry.last_accessed = datetime.utcnow() - timedelta(days=60)

        start = time.time()
        pruned = pool.prune_expired()
        elapsed = time.time() - start

        assert pruned == 100
        assert elapsed < 1.0


class TestCoordinatorStats:
    """协调器统计信息测试"""

    def test_get_coordinator_stats(self):
        """测试获取协调器统计信息"""
        coordinator = MemoryRetrievalCoordinator(
            memory_pool=UnifiedMemoryPool(),
        )
        conv_id = "conv-stats-001"

        coordinator.add_conversation_turn(
            conversation_id=conv_id,
            role="user",
            content="测试对话",
        )

        stats = coordinator.get_coordinator_stats()
        assert "memory_pool" in stats
        assert "source_weights" in stats
        assert "scoring_weights" in stats
        assert "active_conversations" in stats
        assert stats["active_conversations"] >= 1

    def test_source_weights_in_stats(self):
        """测试统计信息包含来源权重"""
        coordinator = MemoryRetrievalCoordinator(
            memory_pool=UnifiedMemoryPool(),
            source_weights=RetrievalSourceWeights(
                short_term=0.4,
                document=0.3,
                long_term=0.2,
                external=0.1,
            ),
        )

        stats = coordinator.get_coordinator_stats()
        assert stats["source_weights"]["short_term"] == pytest.approx(0.4)
        assert stats["source_weights"]["document"] == pytest.approx(0.3)
        assert stats["source_weights"]["long_term"] == pytest.approx(0.2)
        assert stats["source_weights"]["external"] == pytest.approx(0.1)

    def test_scoring_weights_in_stats(self):
        """测试统计信息包含评分权重"""
        coordinator = MemoryRetrievalCoordinator(
            memory_pool=UnifiedMemoryPool(),
            scoring_weights=ScoringWeights(
                semantic=0.6,
                importance=0.25,
                recency=0.15,
            ),
        )

        stats = coordinator.get_coordinator_stats()
        assert stats["scoring_weights"]["semantic"] == pytest.approx(0.6)
        assert stats["scoring_weights"]["importance"] == pytest.approx(0.25)
        assert stats["scoring_weights"]["recency"] == pytest.approx(0.15)


def generate_test_report():
    """生成测试报告"""
    report = {
        "test_suite": "多轮对话记忆引用测试",
        "test_categories": {
            "基础记忆功能测试": [
                "测试单轮对话记忆保存",
                "测试多轮对话记忆保存",
                "测试短期记忆容量限制",
                "测试记忆过期清理",
            ],
            "记忆检索测试": [
                "测试当前会话记忆检索",
                "测试跨会话记忆检索",
                "测试记忆与文档混合检索",
                "测试记忆检索排序正确性",
            ],
            "记忆引用测试": [
                "测试答案中是否正确引用记忆内容",
                "测试记忆引用的准确率",
                "测试多轮对话中的指代消解",
                "测试记忆内容的时效性权重",
            ],
            "重要性测试": [
                "测试重要记忆的自动晋升",
                "测试频繁访问的记忆重要性提升",
                "测试手动标注重要记忆",
                "测试长期记忆的保存",
            ],
            "集成测试": [
                "测试完整的多轮对话流程",
                "测试问答系统中记忆的实际应用",
                "测试记忆对答案质量的提升效果",
                "测试记忆与检索融合的性能",
            ],
            "边界情况测试": [
                "空会话测试",
                "超长对话测试",
                "重复内容记忆去重",
                "异常输入处理",
            ],
            "性能测试": [
                "10轮对话的记忆检索耗时",
                "100条记忆的检索性能",
                "记忆写入性能",
            ],
        },
        "mock_helpers": [
            "Mock QAService",
            "Mock MemoryRetrievalCoordinator",
            "测试对话数据生成",
        ],
        "total_test_classes": 22,
        "total_test_cases_approx": 100,
    }
    return report


if __name__ == "__main__":
    report = generate_test_report()
    print(json.dumps(report, ensure_ascii=False, indent=2))
