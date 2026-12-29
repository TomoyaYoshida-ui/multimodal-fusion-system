"""
向量级缓存存储和查询模块
提供问题embedding向量的缓存存储、查询和统计功能
"""
import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional
import hashlib
import json
import logging

from config.settings import settings

logger = logging.getLogger(__name__)


# ==================== 数据模型 ====================

@dataclass
class VectorCacheEntry:
    """
    向量缓存条目数据结构
    
    用于缓存问题文本对应的embedding向量
    
    Attributes:
        question_hash: 问题的唯一哈希值（主键）
        question_text: 原始问题文本（可选，用于调试）
        embedding: 向量数组（float类型）
        embedding_model: 使用的embedding模型名称
        embedding_dimension: 向量维度
        timestamp: 向量生成时间戳
        ttl: 过期时间（秒）
        metadata: 扩展元数据（可选）
        access_count: 访问次数统计
    """
    question_hash: str
    embedding: List[float]
    embedding_model: str
    embedding_dimension: int
    timestamp: datetime
    ttl: int = 86400  # 默认24小时
    question_text: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    access_count: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "question_hash": self.question_hash,
            "embedding": self.embedding,
            "embedding_model": self.embedding_model,
            "embedding_dimension": self.embedding_dimension,
            "timestamp": self.timestamp.isoformat() if isinstance(self.timestamp, datetime) else self.timestamp,
            "ttl": self.ttl,
            "question_text": self.question_text,
            "metadata": self.metadata,
            "access_count": self.access_count
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'VectorCacheEntry':
        """从字典创建实例"""
        timestamp = data.get("timestamp")
        if isinstance(timestamp, str):
            timestamp = datetime.fromisoformat(timestamp)
        elif not isinstance(timestamp, datetime):
            timestamp = datetime.utcnow()
            
        return cls(
            question_hash=data["question_hash"],
            embedding=data["embedding"],
            embedding_model=data["embedding_model"],
            embedding_dimension=data["embedding_dimension"],
            timestamp=timestamp,
            ttl=data.get("ttl", 86400),
            question_text=data.get("question_text"),
            metadata=data.get("metadata"),
            access_count=data.get("access_count", 0)
        )
    
    def to_json(self) -> str:
        """转换为JSON字符串"""
        return json.dumps(self.to_dict(), ensure_ascii=False)
    
    @classmethod
    def from_json(cls, json_str: str) -> 'VectorCacheEntry':
        """从JSON字符串创建实例"""
        data = json.loads(json_str)
        return cls.from_dict(data)
    
    def is_expired(self) -> bool:
        """检查缓存是否过期"""
        elapsed = (datetime.utcnow() - self.timestamp).total_seconds()
        return elapsed > self.ttl
    
    def get_remaining_ttl(self) -> int:
        """获取剩余TTL时间（秒）"""
        elapsed = (datetime.utcnow() - self.timestamp).total_seconds()
        remaining = self.ttl - elapsed
        return max(0, int(remaining))


@dataclass
class VectorCacheStats:
    """
    向量缓存统计信息
    
    Attributes:
        total_entries: 总缓存条目数
        total_vectors_cached: 缓存的向量总数
        total_accesses: 总访问次数
        cache_hits: 缓存命中次数
        cache_misses: 缓存未命中次数
        hit_rate: 命中率（百分比）
        avg_vector_dimension: 平均向量维度
        storage_size_mb: 存储大小（MB）
        oldest_entry_time: 最老条目时间
        newest_entry_time: 最新条目时间
        expired_entries: 累计过期条目数
        cleanup_count: 缓存清理次数
    """
    total_entries: int
    total_vectors_cached: int
    total_accesses: int
    cache_hits: int
    cache_misses: int
    hit_rate: float
    avg_vector_dimension: float = 1024.0
    storage_size_mb: Optional[float] = None
    oldest_entry_time: Optional[datetime] = None
    newest_entry_time: Optional[datetime] = None
    expired_entries: int = 0
    cleanup_count: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "total_entries": self.total_entries,
            "total_vectors_cached": self.total_vectors_cached,
            "total_accesses": self.total_accesses,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "hit_rate": self.hit_rate,
            "avg_vector_dimension": self.avg_vector_dimension,
            "storage_size_mb": self.storage_size_mb,
            "oldest_entry_time": self.oldest_entry_time.isoformat() if self.oldest_entry_time else None,
            "newest_entry_time": self.newest_entry_time.isoformat() if self.newest_entry_time else None,
            "expired_entries": self.expired_entries,
            "cleanup_count": self.cleanup_count
        }


# ==================== 辅助函数 ====================

def generate_question_hash(question: str, model_name: str = None) -> str:
    """
    生成问题的唯一哈希值
    
    考虑模型名称，确保不同模型的向量缓存不会冲突
    
    Args:
        question: 原始问题文本
        model_name: embedding模型名称（可选）
        
    Returns:
        问题的SHA256哈希值（前16位）
    """
    # 规范化问题：去除多余空格、转换为小写
    normalized = ' '.join(question.strip().lower().split())
    
    # 如果指定了模型名称，包含在哈希计算中
    if model_name:
        content = f"{model_name}:{normalized}"
    else:
        content = normalized
    
    # 生成SHA256哈希
    hash_object = hashlib.sha256(content.encode('utf-8'))
    hash_hex = hash_object.hexdigest()
    
    # 返回前16位作为键
    return hash_hex[:16]


# ==================== 缓存管理器 ====================

class VectorCacheManager:
    """
    向量缓存管理器
    
    提供向量缓存的增删改查和统计功能
    
    主要功能：
    - 向量缓存查询和存储
    - 缓存过期管理
    - 访问统计
    - 热点向量分析
    - 批量操作支持
    - 异常处理和降级逻辑
    """
    
    def __init__(
        self,
        redis_url: Optional[str] = None,
        ttl: int = 86400,
        model_name: str = None,
        dimension: int = 1024
    ):
        """
        初始化向量缓存管理器
        
        Args:
            redis_url: Redis连接URL
            ttl: 缓存过期时间（秒），默认24小时
            model_name: 默认embedding模型名称
            dimension: 默认向量维度
        """
        self.ttl = ttl
        self.model_name = model_name or settings.EMBEDDING_MODEL
        self.dimension = dimension or settings.EMBEDDING_DIMENSION
        self.enabled = False
        self._redis = None
        
        # 尝试连接Redis
        try:
            redis_url = redis_url or settings.REDIS_URL
            if redis_url and settings.ENABLE_REDIS_CACHE:
                import redis
                self._redis = redis.from_url(redis_url, decode_responses=False)
                # 测试连接
                self._redis.ping()
                self.enabled = True
                logger.info(f"Vector cache manager initialized (model={self.model_name}, dimension={self.dimension})")
            else:
                logger.info("Redis cache disabled, vector cache will not be used")
                self.enabled = False
        except Exception as e:
            logger.warning(f"Failed to connect to Redis: {e}")
            self.enabled = False
            self._redis = None
    
    # ==================== 查询接口 ====================
    
    def get(self, question: str) -> Optional[VectorCacheEntry]:
        """
        根据问题文本查询向量缓存
        
        Args:
            question: 问题文本
            
        Returns:
            向量缓存条目，如果不存在或已过期则返回None
        """
        if not self.enabled:
            return None
            
        question_hash = generate_question_hash(question, self.model_name)
        cache_key = f"qa:embedding:{question_hash}"
        
        try:
            cached_data = self._redis.get(cache_key)
            if cached_data:
                entry = VectorCacheEntry.from_json(cached_data.decode('utf-8'))
                
                # 检查是否过期
                if entry.is_expired():
                    self.delete_by_key(cache_key)
                    self._record_expired()
                    self._record_miss()
                    return None
                
                # 更新访问计数
                self._increment_access_count(cache_key, entry)
                self._record_hit()
                
                return entry
            else:
                self._record_miss()
        except Exception as e:
            logger.error(f"Error getting vector cache: {e}")
            self._record_miss()
            
        return None
    
    def get_embedding(self, question: str) -> Optional[List[float]]:
        """
        直接获取问题的embedding向量（便捷方法）
        
        Args:
            question: 问题文本
            
        Returns:
            embedding向量，如果不存在则返回None
        """
        entry = self.get(question)
        return entry.embedding if entry else None
    
    def get_by_hash(self, question_hash: str) -> Optional[VectorCacheEntry]:
        """
        根据问题哈希查询向量缓存
        
        Args:
            question_hash: 问题哈希值
            
        Returns:
            向量缓存条目
        """
        if not self.enabled:
            return None
            
        cache_key = f"qa:embedding:{question_hash}"
        
        try:
            cached_data = self._redis.get(cache_key)
            if cached_data:
                return VectorCacheEntry.from_json(cached_data.decode('utf-8'))
        except Exception as e:
            logger.error(f"Error getting vector cache by hash: {e}")
            
        return None
    
    def get_batch(self, questions: List[str]) -> Dict[str, Optional[List[float]]]:
        """
        批量查询向量缓存
        
        Args:
            questions: 问题列表
            
        Returns:
            字典，键为问题，值为embedding向量（None表示未缓存）
        """
        results = {}
        for question in questions:
            embedding = self.get_embedding(question)
            results[question] = embedding
        return results
    
    def get_missing_indices(self, questions: List[str]) -> List[int]:
        """
        获取未缓存的文本索引列表
        
        用于批量embedding时过滤已缓存的文本
        
        Args:
            questions: 问题列表
            
        Returns:
            未缓存的索引列表
        """
        missing_indices = []
        for i, question in enumerate(questions):
            if self.get(question) is None:
                missing_indices.append(i)
        return missing_indices
    
    # ==================== 存储接口 ====================
    
    def set(
        self,
        question: str,
        embedding: List[float],
        question_text: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        存储问题的向量到缓存
        
        Args:
            question: 问题文本
            embedding: embedding向量
            question_text: 原始问题文本（可选，用于调试）
            metadata: 扩展元数据（可选）
            
        Returns:
            是否存储成功
        """
        if not self.enabled:
            return False
            
        question_hash = generate_question_hash(question, self.model_name)
        cache_key = f"qa:embedding:{question_hash}"
        
        entry = VectorCacheEntry(
            question_hash=question_hash,
            embedding=embedding,
            embedding_model=self.model_name,
            embedding_dimension=len(embedding),
            timestamp=datetime.utcnow(),
            ttl=self.ttl,
            question_text=question_text or question,
            metadata=metadata,
            access_count=0
        )
        
        try:
            # 存储缓存数据（使用二进制存储以提高性能）
            self._redis.setex(cache_key, self.ttl, entry.to_json().encode('utf-8'))
            
            # 更新时间索引
            timestamp_score = datetime.utcnow().timestamp()
            self._redis.zadd("qa:embedding:by_time", {cache_key: timestamp_score})
            
            # 更新维度统计
            dimension_key = f"qa:embedding:stats:dimension:{len(embedding)}"
            self._redis.incr(dimension_key)
            
            logger.debug(f"Vector cache set: {question_hash} (dimension={len(embedding)})")
            return True
        except Exception as e:
            logger.error(f"Error setting vector cache: {e}")
            return False
    
    def set_batch(
        self,
        questions: List[str],
        embeddings: List[List[float]]
    ) -> int:
        """
        批量存储向量到缓存
        
        Args:
            questions: 问题列表
            embeddings: 向量列表
            
        Returns:
            成功存储的数量
        """
        success_count = 0
        for question, embedding in zip(questions, embeddings):
            if self.set(question, embedding):
                success_count += 1
        return success_count
    
    def set_entry(self, entry: VectorCacheEntry) -> bool:
        """
        存储向量缓存条目
        
        Args:
            entry: 向量缓存条目对象
            
        Returns:
            是否存储成功
        """
        if not self.enabled:
            return False
            
        cache_key = f"qa:embedding:{entry.question_hash}"
        
        try:
            self._redis.setex(cache_key, self.ttl, entry.to_json().encode('utf-8'))
            
            # 更新时间索引
            timestamp_score = entry.timestamp.timestamp()
            self._redis.zadd("qa:embedding:by_time", {cache_key: timestamp_score})
            
            return True
        except Exception as e:
            logger.error(f"Error setting vector cache entry: {e}")
            return False
    
    # ==================== 更新接口 ====================
    
    def update_ttl(self, question: str, new_ttl: int) -> bool:
        """
        更新缓存的TTL
        
        Args:
            question: 问题文本
            new_ttl: 新的过期时间（秒）
            
        Returns:
            是否更新成功
        """
        if not self.enabled:
            return False
            
        question_hash = generate_question_hash(question, self.model_name)
        cache_key = f"qa:embedding:{question_hash}"
        
        try:
            cached_data = self._redis.get(cache_key)
            if cached_data:
                entry = VectorCacheEntry.from_json(cached_data.decode('utf-8'))
                entry.ttl = new_ttl
                entry.timestamp = datetime.utcnow()  # 更新时间戳
                
                # 重新存储
                self._redis.setex(cache_key, new_ttl, entry.to_json().encode('utf-8'))
                return True
        except Exception as e:
            logger.error(f"Error updating TTL: {e}")
            
        return False
    
    def refresh_ttl(self, question: str) -> bool:
        """
        刷新缓存的TTL（延长过期时间）
        
        Args:
            question: 问题文本
            
        Returns:
            是否刷新成功
        """
        return self.update_ttl(question, self.ttl)
    
    # ==================== 删除接口 ====================
    
    def delete(self, question: str) -> bool:
        """
        删除问题的向量缓存
        
        Args:
            question: 问题文本
            
        Returns:
            是否删除成功
        """
        if not self.enabled:
            return False
            
        question_hash = generate_question_hash(question, self.model_name)
        cache_key = f"qa:embedding:{question_hash}"
        
        return self.delete_by_key(cache_key)
    
    def delete_by_key(self, cache_key: str) -> bool:
        """
        根据缓存键删除
        
        Args:
            cache_key: 缓存键
            
        Returns:
            是否删除成功
        """
        if not self.enabled:
            return False
            
        try:
            # 获取缓存条目以更新维度统计
            cached_data = self._redis.get(cache_key)
            if cached_data:
                entry = VectorCacheEntry.from_json(cached_data.decode('utf-8'))
                dimension_key = f"qa:embedding:stats:dimension:{entry.embedding_dimension}"
                self._redis.decr(dimension_key)
            
            # 删除缓存数据
            self._redis.delete(cache_key)
            
            # 删除时间索引
            self._redis.zrem("qa:embedding:by_time", cache_key)
            
            # 删除热点索引
            self._redis.zrem("qa:embedding:hot_vectors", cache_key)
            
            logger.debug(f"Vector cache deleted: {cache_key}")
            return True
        except Exception as e:
            logger.error(f"Error deleting vector cache: {e}")
            return False
    
    def clear_expired(self) -> int:
        """
        清除过期缓存
        
        Returns:
            清除的缓存数量
        """
        if not self.enabled:
            return 0
            
        try:
            # 计算过期时间戳
            expired_timestamp = (datetime.utcnow() - timedelta(seconds=self.ttl)).timestamp()
            
            # 获取过期的缓存键
            expired_keys = self._redis.zrangebyscore(
                "qa:embedding:by_time",
                "-inf",
                expired_timestamp
            )
            
            # 删除过期缓存
            if expired_keys:
                for key in expired_keys:
                    self.delete_by_key(key.decode('utf-8') if isinstance(key, bytes) else key)
                
                # 记录过期统计
                self._record_expired(len(expired_keys))
                self._record_cleanup()
                
                logger.info(f"Clear {len(expired_keys)} expired vector cache entries")
            
            return len(expired_keys)
        except Exception as e:
            logger.error(f"Error clearing expired vector cache: {e}")
            return 0
    
    def clear_all(self) -> bool:
        """
        清空所有向量缓存
        
        Returns:
            是否清空成功
        """
        if not self.enabled:
            return False
            
        try:
            # 获取所有向量缓存键
            all_keys = self._redis.keys("qa:embedding:*")
            
            # 删除所有缓存
            if all_keys:
                self._redis.delete(*all_keys)
            
            # 删除索引和统计
            self._redis.delete("qa:embedding:by_time")
            self._redis.delete("qa:embedding:hot_vectors")
            self._redis.delete("qa:embedding:stats:global")
            
            # 删除维度统计
            dimension_keys = self._redis.keys("qa:embedding:stats:dimension:*")
            if dimension_keys:
                self._redis.delete(*dimension_keys)
            
            logger.info("All vector cache cleared")
            return True
        except Exception as e:
            logger.error(f"Error clearing all vector cache: {e}")
            return False
    
    # ==================== 统计接口 ====================
    
    def get_stats(self) -> VectorCacheStats:
        """
        获取向量缓存统计信息
        
        Returns:
            向量缓存统计对象
        """
        if not self.enabled:
            return VectorCacheStats(
                total_entries=0,
                total_vectors_cached=0,
                total_accesses=0,
                cache_hits=0,
                cache_misses=0,
                hit_rate=0.0,
                expired_entries=0,
                cleanup_count=0
            )
            
        try:
            # 获取总条目数
            total_entries = self._redis.zcard("qa:embedding:by_time")
            
            # 获取全局统计
            stats_data = self._redis.get("qa:embedding:stats:global")
            if stats_data:
                stats = json.loads(stats_data)
                cache_hits = stats.get("cache_hits", 0)
                cache_misses = stats.get("cache_misses", 0)
                total_accesses = stats.get("total_accesses", 0)
                expired_entries = stats.get("expired_entries", 0)
                cleanup_count = stats.get("cleanup_count", 0)
            else:
                cache_hits = 0
                cache_misses = 0
                total_accesses = 0
                expired_entries = 0
                cleanup_count = 0
            
            # 计算命中率
            total_requests = cache_hits + cache_misses
            hit_rate = (cache_hits / total_requests * 100) if total_requests > 0 else 0.0
            
            # 获取存储大小（估算）
            storage_size_mb = total_entries * 4.0 / 1024  # 每个向量约4KB
            
            # 获取时间范围
            oldest_time = None
            newest_time = None
            if total_entries > 0:
                oldest_key = self._redis.zrange("qa:embedding:by_time", 0, 0)
                newest_key = self._redis.zrange("qa:embedding:by_time", -1, -1)
                
                if oldest_key:
                    oldest_score = self._redis.zscore("qa:embedding:by_time", oldest_key[0])
                    if oldest_score:
                        oldest_time = datetime.fromtimestamp(oldest_score)
                
                if newest_key:
                    newest_score = self._redis.zscore("qa:embedding:by_time", newest_key[0])
                    if newest_score:
                        newest_time = datetime.fromtimestamp(newest_score)
            
            return VectorCacheStats(
                total_entries=total_entries,
                total_vectors_cached=total_entries,  # 每个条目一个向量
                total_accesses=total_accesses,
                cache_hits=cache_hits,
                cache_misses=cache_misses,
                hit_rate=round(hit_rate, 2),
                avg_vector_dimension=self.dimension,
                storage_size_mb=round(storage_size_mb, 2),
                oldest_entry_time=oldest_time,
                newest_entry_time=newest_time,
                expired_entries=expired_entries,
                cleanup_count=cleanup_count
            )
        except Exception as e:
            logger.error(f"Error getting vector cache stats: {e}")
            return VectorCacheStats(
                total_entries=0,
                total_vectors_cached=0,
                total_accesses=0,
                cache_hits=0,
                cache_misses=0,
                hit_rate=0.0,
                expired_entries=0,
                cleanup_count=0
            )
    
    def get_hot_vectors(self, limit: int = 10) -> List[VectorCacheEntry]:
        """
        获取热点向量
        
        Args:
            limit: 返回数量限制
            
        Returns:
            热点向量列表
        """
        if not self.enabled:
            return []
            
        try:
            # 获取访问次数最高的缓存键
            hot_keys = self._redis.zrevrange("qa:embedding:hot_vectors", 0, limit - 1)
            
            # 获取缓存条目
            hot_entries = []
            for key in hot_keys:
                cached_data = self._redis.get(key)
                if cached_data:
                    hot_entries.append(
                        VectorCacheEntry.from_json(cached_data.decode('utf-8'))
                    )
            
            return hot_entries
        except Exception as e:
            logger.error(f"Error getting hot vectors: {e}")
            return []
    
    def _record_hit(self) -> None:
        """记录一次缓存命中"""
        if not self.enabled:
            return
            
        try:
            stats_data = self._redis.get("qa:embedding:stats:global")
            if stats_data:
                stats = json.loads(stats_data)
                stats["cache_hits"] = stats.get("cache_hits", 0) + 1
                stats["total_accesses"] = stats.get("total_accesses", 0) + 1
            else:
                stats = {"cache_hits": 1, "cache_misses": 0, "total_accesses": 1}
            
            self._redis.set("qa:embedding:stats:global", json.dumps(stats))
        except Exception as e:
            logger.warning(f"Error recording hit: {e}")
    
    def _record_miss(self) -> None:
        """记录一次缓存未命中"""
        if not self.enabled:
            return
            
        try:
            stats_data = self._redis.get("qa:embedding:stats:global")
            if stats_data:
                stats = json.loads(stats_data)
                stats["cache_misses"] = stats.get("cache_misses", 0) + 1
                stats["total_accesses"] = stats.get("total_accesses", 0) + 1
            else:
                stats = {"cache_hits": 0, "cache_misses": 1, "total_accesses": 1}
            
            self._redis.set("qa:embedding:stats:global", json.dumps(stats))
        except Exception as e:
            logger.warning(f"Error recording miss: {e}")
    
    def _record_expired(self, count: int = 1) -> None:
        """记录过期缓存条目"""
        if not self.enabled:
            return
            
        try:
            stats_data = self._redis.get("qa:embedding:stats:global")
            if stats_data:
                stats = json.loads(stats_data)
                stats["expired_entries"] = stats.get("expired_entries", 0) + count
            else:
                stats = {"cache_hits": 0, "cache_misses": 0, "total_accesses": 0, "expired_entries": count, "cleanup_count": 0}
            
            self._redis.set("qa:embedding:stats:global", json.dumps(stats))
        except Exception as e:
            logger.warning(f"Error recording expired entries: {e}")
    
    def _record_cleanup(self) -> None:
        """记录一次缓存清理"""
        if not self.enabled:
            return
            
        try:
            stats_data = self._redis.get("qa:embedding:stats:global")
            if stats_data:
                stats = json.loads(stats_data)
                stats["cleanup_count"] = stats.get("cleanup_count", 0) + 1
            else:
                stats = {"cache_hits": 0, "cache_misses": 0, "total_accesses": 0, "expired_entries": 0, "cleanup_count": 1}
            
            self._redis.set("qa:embedding:stats:global", json.dumps(stats))
        except Exception as e:
            logger.warning(f"Error recording cleanup: {e}")
    
    def _increment_access_count(self, cache_key: str, entry: VectorCacheEntry) -> None:
        """
        增加访问计数
        
        Args:
            cache_key: 缓存键
            entry: 缓存条目
        """
        try:
            entry.access_count += 1
            self._redis.setex(cache_key, self.ttl, entry.to_json().encode('utf-8'))
            
            # 更新热点向量排序
            self._redis.zadd("qa:embedding:hot_vectors", {cache_key: entry.access_count})
        except Exception as e:
            logger.warning(f"Error incrementing access count: {e}")
    
    def is_enabled(self) -> bool:
        """
        检查缓存是否启用
        
        Returns:
            是否启用
        """
        return self.enabled


# ==================== 全局实例 ====================

_vector_cache_manager: Optional[VectorCacheManager] = None


def get_vector_cache_manager() -> VectorCacheManager:
    """
    获取全局向量缓存管理器实例
    
    Returns:
        VectorCacheManager实例
    """
    global _vector_cache_manager
    if _vector_cache_manager is None:
        redis_url = settings.REDIS_URL
        ttl = settings.VECTOR_CACHE_TTL_SECONDS
        model_name = settings.EMBEDDING_MODEL
        dimension = settings.EMBEDDING_DIMENSION
        _vector_cache_manager = VectorCacheManager(
            redis_url=redis_url,
            ttl=ttl,
            model_name=model_name,
            dimension=dimension
        )
    return _vector_cache_manager


# ==================== CachedEmbeddingService ====================

class CachedEmbeddingService:
    """
    增强的Embedding服务，集成向量缓存
    
    在原有EmbeddingService基础上，添加向量级缓存支持
    实现自动缓存embedding结果，减少重复计算
    """
    
    def __init__(self, embedding_service, cache_manager: Optional[VectorCacheManager] = None):
        """
        初始化缓存增强的Embedding服务
        
        Args:
            embedding_service: 域始EmbeddingService实例
            cache_manager: 向量缓存管理器实例（可选，默认使用全局实例）
        """
        self._embedding_service = embedding_service
        self._cache_manager = cache_manager or get_vector_cache_manager()
        self._fallback_cache = None  # 降级时使用的本地缓存
        
        # 如果Redis缓存未启用，初始化本地降级缓存
        if not self._cache_manager.is_enabled():
            self._init_fallback_cache()
    
    def _init_fallback_cache(self) -> None:
        """初始化本地降级缓存（使用diskcache）"""
        try:
            import diskcache
            from pathlib import Path
            
            cache_path = Path(settings.CACHE_DIR) / "embeddings"
            cache_path.mkdir(parents=True, exist_ok=True)
            self._fallback_cache = diskcache.Cache(str(cache_path))
            logger.info("Fallback diskcache initialized for embedding cache")
        except ImportError:
            self._fallback_cache = None
            logger.warning("diskcache not available, embedding cache disabled")
    
    def _get_fallback_cache_key(self, text: str) -> str:
        """生成降级缓存的键"""
        model_name = self._embedding_service.model_name if hasattr(self._embedding_service, 'model_name') else 'default'
        content = f"{model_name}:{text}"
        return hashlib.sha256(content.encode('utf-8')).hexdigest()
    
    def embed_text(self, text: str) -> List[float]:
        """
        将单个文本转换为向量（带缓存）
        
        流程：
        1. 尝试从向量缓存获取（Redis优先）
        2. 如果缓存命中，直接返回
        3. 如果缓存未命中，调用embedding模型
        4. 将结果存入向量缓存
        
        Args:
            text: 输入文本
            
        Returns:
            embedding向量
        """
        # 尝试从Redis向量缓存获取
        if self._cache_manager.is_enabled():
            cached_embedding = self._cache_manager.get_embedding(text)
            if cached_embedding is not None:
                logger.debug(f"Vector cache hit for: {text[:50]}...")
                return cached_embedding
        
        # 尝试从降级缓存获取
        if self._fallback_cache is not None:
            fallback_key = self._get_fallback_cache_key(text)
            cached = self._fallback_cache.get(fallback_key)
            if cached is not None:
                logger.debug(f"Fallback cache hit for: {text[:50]}...")
                return cached
        
        # 缓存未命中，调用embedding模型
        logger.debug(f"Vector cache miss for: {text[:50]}...")
        embedding = self._embedding_service.embed_text(text)
        
        # 存入Redis向量缓存
        if self._cache_manager.is_enabled() and embedding:
            self._cache_manager.set(text, embedding)
        
        # 存入降级缓存
        if self._fallback_cache is not None and embedding:
            fallback_key = self._get_fallback_cache_key(text)
            self._fallback_cache.set(fallback_key, embedding, expire=settings.CACHE_TTL)
        
        return embedding
    
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """
        批量向量化（带缓存）
        
        流程：
        1. 批量查询向量缓存
        2. 确定未缓存的文本
        3. 仅对未缓存文本调用embedding模型
        4. 存入向量缓存
        5. 合并结果返回
        
        Args:
            texts: 输入文本列表
            
        Returns:
            向量列表
        """
        if not texts:
            return []
        
        # 获取未缓存的索引
        missing_indices = []
        cached_results = {}
        
        if self._cache_manager.is_enabled():
            missing_indices = self._cache_manager.get_missing_indices(texts)
            # 获取已缓存的向量
            for i, text in enumerate(texts):
                if i not in missing_indices:
                    embedding = self._cache_manager.get_embedding(text)
                    if embedding is not None:
                        cached_results[i] = embedding
                    else:
                        missing_indices.append(i)
        elif self._fallback_cache is not None:
            # 使用降级缓存检查
            for i, text in enumerate(texts):
                fallback_key = self._get_fallback_cache_key(text)
                cached = self._fallback_cache.get(fallback_key)
                if cached is not None:
                    cached_results[i] = cached
                else:
                    missing_indices.append(i)
        else:
            # 无缓存，全部需要计算
            missing_indices = list(range(len(texts)))
        
        # 如果所有都已缓存，直接返回
        if not missing_indices:
            return [cached_results[i] for i in range(len(texts))]
        
        # 仅对未缓存文本调用embedding模型
        missing_texts = [texts[i] for i in missing_indices]
        new_embeddings = self._embedding_service.embed_batch(missing_texts)
        
        # 存入Redis向量缓存
        if self._cache_manager.is_enabled():
            self._cache_manager.set_batch(missing_texts, new_embeddings)
        
        # 存入降级缓存
        if self._fallback_cache is not None:
            for text, embedding in zip(missing_texts, new_embeddings):
                fallback_key = self._get_fallback_cache_key(text)
                self._fallback_cache.set(fallback_key, embedding, expire=settings.CACHE_TTL)
        
        # 合并结果
        final_embeddings = []
        for i in range(len(texts)):
            if i in cached_results:
                final_embeddings.append(cached_results[i])
            else:
                # 找到对应的embedding
                idx = missing_indices.index(i)
                final_embeddings.append(new_embeddings[idx])
        
        return final_embeddings
    
    def get_dimension(self) -> int:
        """获取向量维度"""
        return self._embedding_service.get_dimension()
    
    def get_runtime_info(self) -> Dict[str, Any]:
        """获取运行时信息"""
        info = self._embedding_service.get_runtime_info() if hasattr(self._embedding_service, 'get_runtime_info') else {}
        info["vector_cache_enabled"] = self._cache_manager.is_enabled()
        info["fallback_cache_enabled"] = self._fallback_cache is not None
        return info
    
    def clear_cache(self) -> None:
        """清空所有缓存"""
        if self._cache_manager.is_enabled():
            self._cache_manager.clear_all()
        if self._fallback_cache is not None:
            self._fallback_cache.clear()
        if hasattr(self._embedding_service, 'clear_cache'):
            self._embedding_service.clear_cache()
    
    def get_cache_stats(self) -> VectorCacheStats:
        """获取缓存统计信息"""
        return self._cache_manager.get_stats()


def get_cached_embedding_service(embedding_service=None) -> CachedEmbeddingService:
    """
    获取缓存增强的Embedding服务实例
    
    Args:
        embedding_service: 域始EmbeddingService实例（可选，默认使用全局实例）
        
    Returns:
        CachedEmbeddingService实例
    """
    if embedding_service is None:
        from services.embedding.embedding_service import get_embedding_service
        embedding_service = get_embedding_service()
    
    return CachedEmbeddingService(embedding_service)


# ==================== 缓存预热模块 ====================

@dataclass
class WarmupResult:
    """
    缓存预热结果
    
    Attributes:
        total_queries: 总查询数量
        success_count: 成功预热数量
        skipped_count: 跳过数量（已缓存）
        failed_count: 失败数量
        duration_seconds: 耗时（秒）
    """
    total_queries: int
    success_count: int
    skipped_count: int
    failed_count: int
    duration_seconds: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_queries": self.total_queries,
            "success_count": self.success_count,
            "skipped_count": self.skipped_count,
            "failed_count": self.failed_count,
            "duration_seconds": round(self.duration_seconds, 2),
            "success_rate": round(self.success_count / max(self.total_queries, 1) * 100, 2)
        }


class VectorCacheWarmer:
    """
    向量缓存预热器
    
    提供从多种来源提取高频问题并进行预向量化的功能
    """
    
    def __init__(
        self,
        cache_manager: Optional[VectorCacheManager] = None,
        embedding_service: Optional[Any] = None,
    ):
        """
        初始化缓存预热器
        
        Args:
            cache_manager: 向量缓存管理器实例
            embedding_service: Embedding服务实例
        """
        self._cache_manager = cache_manager or get_vector_cache_manager()
        self._embedding_service = embedding_service
        self._fallback_cache = None
        
        # 初始化降级缓存
        try:
            import diskcache
            from pathlib import Path
            cache_path = Path(settings.CACHE_DIR) / "embeddings"
            cache_path.mkdir(parents=True, exist_ok=True)
            self._fallback_cache = diskcache.Cache(str(cache_path))
        except Exception:
            self._fallback_cache = None
    
    @property
    def embedding_service(self):
        """获取Embedding服务（懒加载）"""
        if self._embedding_service is None:
            from services.embedding.embedding_service import get_embedding_service
            self._embedding_service = get_embedding_service()
        return self._embedding_service
    
    def warmup(
        self,
        queries: List[str],
        force: bool = False,
        batch_size: int = 32
    ) -> WarmupResult:
        """
        预热一组查询的向量缓存
        
        Args:
            queries: 查询文本列表
            force: 是否强制重新计算（跳过现有缓存）
            batch_size: 批处理大小
            
        Returns:
            预热结果
        """
        import time
        start_time = time.time()
        
        if not queries:
            return WarmupResult(
                total_queries=0,
                success_count=0,
                skipped_count=0,
                failed_count=0,
                duration_seconds=0.0
            )
        
        # 去重
        unique_queries = list(dict.fromkeys([q.strip() for q in queries if q and q.strip()]))
        total = len(unique_queries)
        
        if total == 0:
            return WarmupResult(
                total_queries=0,
                success_count=0,
                skipped_count=0,
                failed_count=0,
                duration_seconds=0.0
            )
        
        success_count = 0
        skipped_count = 0
        failed_count = 0
        
        # 分批处理
        for i in range(0, total, batch_size):
            batch = unique_queries[i:i + batch_size]
            
            # 过滤已缓存的查询
            if not force:
                to_process = []
                for query in batch:
                    try:
                        if self._cache_manager.is_enabled():
                            if self._cache_manager.get_embedding(query) is not None:
                                skipped_count += 1
                                continue
                        elif self._fallback_cache is not None:
                            key = self._get_fallback_key(query)
                            if self._fallback_cache.get(key) is not None:
                                skipped_count += 1
                                continue
                        to_process.append(query)
                    except Exception:
                        to_process.append(query)
            else:
                to_process = batch
            
            if not to_process:
                continue
            
            # 批量向量化
            try:
                embeddings = self.embedding_service.embed_batch(to_process)
                
                # 存入缓存
                for query, embedding in zip(to_process, embeddings):
                    if embedding:
                        try:
                            if self._cache_manager.is_enabled():
                                self._cache_manager.set(query, embedding)
                            elif self._fallback_cache is not None:
                                key = self._get_fallback_key(query)
                                self._fallback_cache.set(key, embedding, expire=settings.CACHE_TTL)
                            success_count += 1
                        except Exception as e:
                            logger.warning(f"Failed to cache embedding for query '{query[:30]}...': {e}")
                            failed_count += 1
                    else:
                        failed_count += 1
            except Exception as e:
                logger.error(f"Batch embedding failed for {len(to_process)} queries: {e}")
                failed_count += len(to_process)
        
        duration = time.time() - start_time
        
        result = WarmupResult(
            total_queries=total,
            success_count=success_count,
            skipped_count=skipped_count,
            failed_count=failed_count,
            duration_seconds=duration
        )
        
        logger.info(
            f"Vector cache warmup completed: {result.success_count}/{result.total_queries} "
            f"success, {result.skipped_count} skipped, {result.failed_count} failed "
            f"in {result.duration_seconds:.2f}s"
        )
        
        return result
    
    def _get_fallback_key(self, text: str) -> str:
        """生成降级缓存的键"""
        model_name = self.embedding_service.model_name if hasattr(self.embedding_service, 'model_name') else 'default'
        content = f"{model_name}:{text}"
        return hashlib.sha256(content.encode('utf-8')).hexdigest()
    
    def warmup_from_hot_vectors(
        self,
        limit: int = 100,
        force: bool = False
    ) -> WarmupResult:
        """
        从热点向量中提取高频问题进行预热
        
        注意：这主要用于验证热点向量的完整性
        实际的热点向量已经在缓存中了
        
        Args:
            limit: 提取的热点问题数量
            force: 是否强制重新计算
            
        Returns:
            预热结果
        """
        hot_vectors = self._cache_manager.get_hot_vectors(limit=limit)
        queries = [v.question_text for v in hot_vectors if v.question_text]
        return self.warmup(queries, force=force)
    
    def warmup_from_answer_cache(
        self,
        limit: int = 100,
        force: bool = False
    ) -> WarmupResult:
        """
        从答案缓存中提取高频问题进行预热
        
        Args:
            limit: 提取的问题数量
            force: 是否强制重新计算
            
        Returns:
            预热结果
        """
        try:
            from services.qa.cache import get_cache_manager
            answer_cache = get_cache_manager()
            
            if not answer_cache.is_enabled():
                logger.warning("Answer cache not enabled, cannot warmup from answer cache")
                return WarmupResult(
                    total_queries=0,
                    success_count=0,
                    skipped_count=0,
                    failed_count=0
                )
            
            # 获取热点问题
            hot_questions = answer_cache.get_hot_questions(limit=limit)
            queries = [q.question for q in hot_questions if hasattr(q, 'question')]
            
            return self.warmup(queries, force=force)
        except Exception as e:
            logger.warning(f"Failed to warmup from answer cache: {e}")
            return WarmupResult(
                total_queries=0,
                success_count=0,
                skipped_count=0,
                failed_count=0
            )
    
    def warmup_common_queries(
        self,
        database_id: Optional[str] = None,
        limit: int = 50,
        force: bool = False
    ) -> WarmupResult:
        """
        使用常见问题模板进行预热
        
        对于新系统，可以使用一些常见的通用问题进行预热
        
        Args:
            database_id: 知识库ID（预留，用于将来的知识库特定预热）
            limit: 预热的问题数量
            force: 是否强制重新计算
            
        Returns:
            预热结果
        """
        common_queries = [
            "什么是",
            "介绍一下",
            "如何使用",
            "使用方法",
            "工作原理",
            "主要功能",
            "系统架构",
            "技术方案",
            "性能优化",
            "最佳实践",
            "常见问题",
            "故障排查",
            "部署指南",
            "配置说明",
            "API文档",
        ]
        
        queries = common_queries[:limit]
        return self.warmup(queries, force=force)


# 全局缓存预热器实例
_vector_cache_warmer: Optional[VectorCacheWarmer] = None


def get_vector_cache_warmer() -> VectorCacheWarmer:
    """
    获取全局向量缓存预热器实例
    
    Returns:
        VectorCacheWarmer实例
    """
    global _vector_cache_warmer
    if _vector_cache_warmer is None:
        _vector_cache_warmer = VectorCacheWarmer()
    return _vector_cache_warmer


async def vector_cache_cleanup_task(interval_seconds: int = 3600):
    """
    定期清理过期向量缓存的后台任务
    
    Args:
        interval_seconds: 清理间隔（秒），默认1小时
    """
    logger.info(f"Starting vector cache cleanup task with interval {interval_seconds}s")
    
    while True:
        try:
            await asyncio.sleep(interval_seconds)
            
            cache_manager = get_vector_cache_manager()
            if cache_manager.is_enabled():
                cleared_count = cache_manager.clear_expired()
                if cleared_count > 0:
                    logger.info(f"[Vector Cache Cleanup] Cleared {cleared_count} expired entries")
                else:
                    logger.debug("[Vector Cache Cleanup] No expired entries found")
                    
        except Exception as e:
            logger.error(f"Error in vector cache cleanup task: {e}", exc_info=True)
            await asyncio.sleep(60)