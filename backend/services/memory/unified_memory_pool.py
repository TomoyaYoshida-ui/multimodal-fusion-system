"""
Unified Memory Pool - 统一记忆池核心模块
实现记忆的统一存储、分层管理和智能检索
"""

import math
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Deque, Dict, List, Optional


class MemoryType(Enum):
    """记忆类型枚举"""

    DOCUMENT_CHUNK = "document_chunk"
    CONVERSATION_TURN = "conversation_turn"
    FACTOID = "factoid"
    USER_PREFERENCE = "user_preference"


class MemorySource(Enum):
    """记忆来源枚举"""

    UPLOADED_DOC = "uploaded_doc"
    WEBCRAWL = "webcrawl"
    CONVERSATION = "conversation"
    EXTERNAL_KG = "external_kg"


class MemoryTier(Enum):
    """记忆分层枚举"""

    SHORT_TERM = "short_term"
    MEDIUM_TERM = "medium_term"
    LONG_TERM = "long_term"


@dataclass
class UnifiedMemoryEntry:
    """统一记忆条目"""

    id: str
    content: str
    memory_type: MemoryType
    source: MemorySource
    metadata: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[List[float]] = None
    importance: float = 0.5
    created_at: datetime = field(default_factory=datetime.utcnow)
    last_accessed: datetime = field(default_factory=datetime.utcnow)
    access_count: int = 0
    tier: MemoryTier = MemoryTier.MEDIUM_TERM
    conversation_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "content": self.content,
            "memory_type": self.memory_type.value,
            "source": self.source.value,
            "metadata": self.metadata,
            "importance": self.importance,
            "created_at": self.created_at.isoformat(),
            "last_accessed": self.last_accessed.isoformat(),
            "access_count": self.access_count,
            "tier": self.tier.value,
            "conversation_id": self.conversation_id,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "UnifiedMemoryEntry":
        return cls(
            id=data["id"],
            content=data["content"],
            memory_type=MemoryType(data["memory_type"]),
            source=MemorySource(data["source"]),
            metadata=data.get("metadata", {}),
            embedding=data.get("embedding"),
            importance=data.get("importance", 0.5),
            created_at=datetime.fromisoformat(data["created_at"]),
            last_accessed=datetime.fromisoformat(data["last_accessed"]),
            access_count=data.get("access_count", 0),
            tier=MemoryTier(data.get("tier", MemoryTier.MEDIUM_TERM.value)),
            conversation_id=data.get("conversation_id"),
        )


@dataclass
class MemorySearchResult:
    """记忆检索结果"""

    entry: UnifiedMemoryEntry
    semantic_score: float = 0.0
    importance_score: float = 0.0
    recency_score: float = 0.0
    final_score: float = 0.0


@dataclass
class MemoryPoolStats:
    """记忆池统计信息"""

    total_memories: int = 0
    by_type: Dict[str, int] = field(default_factory=dict)
    by_source: Dict[str, int] = field(default_factory=dict)
    by_tier: Dict[str, int] = field(default_factory=dict)
    avg_importance: float = 0.0
    total_accesses: int = 0


def _cosine_similarity(v1: List[float], v2: List[float]) -> float:
    if len(v1) != len(v2) or len(v1) == 0:
        return 0.0
    dot = sum(a * b for a, b in zip(v1, v2))
    norm1 = math.sqrt(sum(a * a for a in v1))
    norm2 = math.sqrt(sum(b * b for b in v2))
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot / (norm1 * norm2)


def _simple_text_overlap(query: str, content: str) -> float:
    query_tokens = set(query.lower().split())
    content_tokens = set(content.lower().split())
    if not query_tokens:
        return 0.0
    overlap = query_tokens & content_tokens
    return len(overlap) / len(query_tokens)


class UnifiedMemoryPool:
    """统一记忆池管理器"""

    def __init__(
        self,
        short_term_max_turns: int = 20,
        medium_term_days: int = 30,
        long_term_importance_threshold: float = 0.7,
        semantic_weight: float = 0.5,
        importance_weight: float = 0.3,
        recency_weight: float = 0.2,
        time_decay_half_life_days: float = 7.0,
    ) -> None:
        self._short_term_max_turns = short_term_max_turns
        self._medium_term_days = medium_term_days
        self._long_term_importance_threshold = long_term_importance_threshold
        self._semantic_weight = semantic_weight
        self._importance_weight = importance_weight
        self._recency_weight = recency_weight
        self._time_decay_half_life_days = time_decay_half_life_days

        self._memory_store: Dict[str, UnifiedMemoryEntry] = {}
        self._short_term: Deque[str] = deque(maxlen=short_term_max_turns)
        self._conversation_short_term: Dict[str, Deque[str]] = {}

    def add_memory(self, entry: UnifiedMemoryEntry) -> str:
        if not entry.id:
            entry.id = str(uuid.uuid4())

        entry.created_at = datetime.utcnow()
        entry.last_accessed = datetime.utcnow()
        entry.access_count = 0

        self._assign_tier(entry)
        self._memory_store[entry.id] = entry

        if entry.memory_type == MemoryType.CONVERSATION_TURN and entry.conversation_id:
            if entry.conversation_id not in self._conversation_short_term:
                self._conversation_short_term[entry.conversation_id] = deque(
                    maxlen=self._short_term_max_turns
                )
            self._conversation_short_term[entry.conversation_id].appendleft(entry.id)

        if entry.tier == MemoryTier.SHORT_TERM:
            self._short_term.appendleft(entry.id)

        return entry.id

    def add_memories(self, entries: List[UnifiedMemoryEntry]) -> List[str]:
        return [self.add_memory(entry) for entry in entries]

    def search(
        self,
        query: str,
        top_k: int = 10,
        memory_types: Optional[List[MemoryType]] = None,
        conversation_id: Optional[str] = None,
        query_embedding: Optional[List[float]] = None,
    ) -> List[MemorySearchResult]:
        results: List[MemorySearchResult] = []
        now = datetime.utcnow()

        for entry in self._memory_store.values():
            if memory_types and entry.memory_type not in memory_types:
                continue

            if conversation_id and entry.conversation_id != conversation_id:
                if entry.memory_type == MemoryType.CONVERSATION_TURN:
                    continue

            semantic_score = self._compute_semantic_score(
                query, entry, query_embedding
            )
            importance_score = entry.importance
            recency_score = self._compute_recency_score(entry, now)

            final_score = (
                self._semantic_weight * semantic_score
                + self._importance_weight * importance_score
                + self._recency_weight * recency_score
            )

            results.append(
                MemorySearchResult(
                    entry=entry,
                    semantic_score=semantic_score,
                    importance_score=importance_score,
                    recency_score=recency_score,
                    final_score=final_score,
                )
            )

        results.sort(key=lambda x: x.final_score, reverse=True)
        top_results = results[:top_k]

        for result in top_results:
            self._record_access(result.entry.id)

        return top_results

    def update_importance(self, memory_id: str, importance: float) -> bool:
        if memory_id not in self._memory_store:
            return False
        entry = self._memory_store[memory_id]
        entry.importance = max(0.0, min(1.0, importance))
        self._assign_tier(entry)
        return True

    def delete_memory(self, memory_id: str) -> bool:
        if memory_id not in self._memory_store:
            return False

        entry = self._memory_store[memory_id]

        if entry.conversation_id and entry.conversation_id in self._conversation_short_term:
            dq = self._conversation_short_term[entry.conversation_id]
            if memory_id in dq:
                dq.remove(memory_id)

        del self._memory_store[memory_id]
        return True

    def get_memory_stats(self) -> MemoryPoolStats:
        stats = MemoryPoolStats()
        stats.total_memories = len(self._memory_store)

        total_importance = 0.0
        total_accesses = 0

        for entry in self._memory_store.values():
            type_key = entry.memory_type.value
            stats.by_type[type_key] = stats.by_type.get(type_key, 0) + 1

            source_key = entry.source.value
            stats.by_source[source_key] = stats.by_source.get(source_key, 0) + 1

            tier_key = entry.tier.value
            stats.by_tier[tier_key] = stats.by_tier.get(tier_key, 0) + 1

            total_importance += entry.importance
            total_accesses += entry.access_count

        if stats.total_memories > 0:
            stats.avg_importance = total_importance / stats.total_memories
        stats.total_accesses = total_accesses

        return stats

    def get_memory_by_id(self, memory_id: str) -> Optional[UnifiedMemoryEntry]:
        if memory_id not in self._memory_store:
            return None
        self._record_access(memory_id)
        return self._memory_store[memory_id]

    def get_short_term_memories(
        self, conversation_id: Optional[str] = None
    ) -> List[UnifiedMemoryEntry]:
        if conversation_id:
            dq = self._conversation_short_term.get(conversation_id, deque())
            return [
                self._memory_store[mid]
                for mid in dq
                if mid in self._memory_store
            ]
        return [
            self._memory_store[mid]
            for mid in self._short_term
            if mid in self._memory_store
        ]

    def prune_expired(self) -> int:
        now = datetime.utcnow()
        cutoff = now - timedelta(days=self._medium_term_days)
        to_delete: List[str] = []

        for mid, entry in self._memory_store.items():
            if entry.tier == MemoryTier.LONG_TERM:
                continue
            if entry.last_accessed < cutoff and entry.importance < self._long_term_importance_threshold:
                to_delete.append(mid)

        for mid in to_delete:
            self.delete_memory(mid)

        return len(to_delete)

    def _assign_tier(self, entry: UnifiedMemoryEntry) -> None:
        if entry.importance >= self._long_term_importance_threshold:
            entry.tier = MemoryTier.LONG_TERM
        elif entry.memory_type == MemoryType.CONVERSATION_TURN:
            entry.tier = MemoryTier.SHORT_TERM
        else:
            entry.tier = MemoryTier.MEDIUM_TERM

    def _compute_semantic_score(
        self,
        query: str,
        entry: UnifiedMemoryEntry,
        query_embedding: Optional[List[float]],
    ) -> float:
        if query_embedding and entry.embedding:
            return _cosine_similarity(query_embedding, entry.embedding)
        return _simple_text_overlap(query, entry.content)

    def _compute_recency_score(self, entry: UnifiedMemoryEntry, now: datetime) -> float:
        delta = now - entry.last_accessed
        days = delta.total_seconds() / 86400.0
        if days <= 0:
            return 1.0
        decay = math.pow(0.5, days / self._time_decay_half_life_days)
        return max(0.0, min(1.0, decay))

    def _record_access(self, memory_id: str) -> None:
        if memory_id in self._memory_store:
            entry = self._memory_store[memory_id]
            entry.last_accessed = datetime.utcnow()
            entry.access_count += 1
