"""
Redis缓存管理模块
提供问题级缓存存储和检索功能
"""
import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional
import hashlib
import json
import logging
import numpy as np
from config.settings import settings

logger = logging.getLogger(__name__)


# ==================== 数据模型 ====================

@dataclass
class QACacheEntry:
    """
    问答缓存条目数据结构
    
    Attributes:
        question_hash: 问题的唯一哈希值（主键）
        question: 原始问题文本
        answer: 缓存的答案
        timestamp: 缓存创建时间戳
        ttl: 过期时间（秒）
        hit_count: 缓存命中次数
        sources: 答案来源列表
        metadata: 扩展元数据（可选）
        embedding: 问题的向量表示（用于相似度匹配）
    """
    question_hash: str
    question: str
    answer: str
    timestamp: datetime
    ttl: int = 86400  # 默认24小时
    hit_count: int = 0
    sources: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Optional[Dict[str, Any]] = None
    embedding: Optional[List[float]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "question_hash": self.question_hash,
            "question": self.question,
            "answer": self.answer,
            "timestamp": self.timestamp.isoformat() if isinstance(self.timestamp, datetime) else self.timestamp,
            "ttl": self.ttl,
            "hit_count": self.hit_count,
            "sources": self.sources,
            "metadata": self.metadata,
            "embedding": self.embedding
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'QACacheEntry':
        """从字典创建实例"""
        timestamp = data.get("timestamp")
        if isinstance(timestamp, str):
            timestamp = datetime.fromisoformat(timestamp)
        elif not isinstance(timestamp, datetime):
            timestamp = datetime.utcnow()
            
        return cls(
            question_hash=data["question_hash"],
            question=data["question"],
            answer=data["answer"],
            timestamp=timestamp,
            ttl=data.get("ttl", 86400),
            hit_count=data.get("hit_count", 0),
            sources=data.get("sources", []),
            metadata=data.get("metadata"),
            embedding=data.get("embedding")
        )
    
    def to_json(self) -> str:
        """转换为JSON字符串"""
        return json.dumps(self.to_dict(), ensure_ascii=False)
    
    @classmethod
    def from_json(cls, json_str: str) -> 'QACacheEntry':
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
class QACacheStats:
    """
    缓存统计信息
    
    Attributes:
        total_entries: 总缓存条目数
        total_hits: 总命中次数
        total_misses: 总未命中次数
        similar_hits: 相似匹配命中次数
        hit_rate: 命中率（百分比）
        avg_response_time: 平均响应时间（毫秒）
        expired_entries: 累计过期条目数
        cleanup_count: 缓存清理次数
    """
    total_entries: int
    total_hits: int
    total_misses: int
    hit_rate: float
    similar_hits: int = 0
    avg_response_time: Optional[float] = None
    expired_entries: int = 0
    cleanup_count: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "total_entries": self.total_entries,
            "total_hits": self.total_hits,
            "total_misses": self.total_misses,
            "similar_hits": self.similar_hits,
            "hit_rate": self.hit_rate,
            "avg_response_time": self.avg_response_time,
            "expired_entries": self.expired_entries,
            "cleanup_count": self.cleanup_count
        }


# ==================== 辅助函数 ====================

def generate_question_hash(question: str) -> str:
    """
    生成问题的唯一哈希值
    
    Args:
        question: 原始问题文本
        
    Returns:
        问题的SHA256哈希值（前16位）
    """
    # 规范化问题：去除多余空格、转换为小写
    normalized = ' '.join(question.strip().lower().split())
    
    # 生成SHA256哈希
    hash_object = hashlib.sha256(normalized.encode('utf-8'))
    hash_hex = hash_object.hexdigest()
    
    # 返回前16位作为键
    return hash_hex[:16]


def normalize_question(question: str) -> str:
    """
    规范化问题文本
    
    Args:
        question: 原始问题文本
        
    Returns:
        规范化后的问题文本
    """
    return ' '.join(question.strip().lower().split())


def calculate_cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
    """
    计算两个向量的余弦相似度
    
    Args:
        vec1: 第一个向量
        vec2: 第二个向量
        
    Returns:
        余弦相似度值（0-1之间）
    """
    if not vec1 or not vec2:
        return 0.0
    
    try:
        # 转换为numpy数组
        a = np.array(vec1)
        b = np.array(vec2)
        
        # 计算余弦相似度
        dot_product = np.dot(a, b)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        
        if norm_a == 0 or norm_b == 0:
            return 0.0
        
        similarity = dot_product / (norm_a * norm_b)
        return float(similarity)
    except Exception as e:
        logger.warning(f"Error calculating cosine similarity: {e}")
        return 0.0


# ==================== 缓存管理器 ====================

class QACacheManager:
    """
    问答缓存管理器
    
    提供缓存的增删改查和统计功能，包括：
    - Redis连接管理
    - 缓存查询和存储
    - 相似问题匹配（基于向量相似度）
    - 缓存统计和监控
    - 异常处理和降级逻辑
    """
    
    def __init__(self, redis_url: Optional[str] = None, ttl: int = 86400):
        """
        初始化缓存管理器
        
        Args:
            redis_url: Redis连接URL
            ttl: 缓存过期时间（秒），默认24小时
        """
        self.ttl = ttl
        self.enabled = False
        self._redis = None
        self.similarity_threshold = 0.95  # 相似度阈值
        
        # 尝试连接Redis
        try:
            redis_url = redis_url or settings.REDIS_URL
            if redis_url and settings.ENABLE_REDIS_CACHE:
                import redis
                self._redis = redis.from_url(redis_url, decode_responses=True)
                # 测试连接
                self._redis.ping()
                self.enabled = True
                logger.info("Redis cache manager initialized successfully")
            else:
                logger.info("Redis cache disabled by configuration")
                self.enabled = False
        except Exception as e:
            logger.warning(f"Failed to connect to Redis: {e}. Cache will be disabled.")
            self.enabled = False
            self._redis = None
    
    # ==================== 查询接口 ====================
    
    def get(self, question: str) -> Optional[QACacheEntry]:
        """
        根据问题查询缓存
        
        Args:
            question: 问题文本
            
        Returns:
            缓存条目，如果不存在或已过期则返回None
        """
        if not self.enabled:
            self._record_miss()
            return None
            
        question_hash = generate_question_hash(question)
        cache_key = f"qa:cache:{question_hash}"
        
        try:
            cached_data = self._redis.get(cache_key)
            if cached_data:
                entry = QACacheEntry.from_json(cached_data)
                
                # 检查是否过期
                if entry.is_expired():
                    self.delete_by_hash(question_hash)
                    self._record_expired()
                    self._record_miss()
                    return None
                
                # 更新命中计数
                self._increment_hit_count(cache_key, entry)
                self._record_hit()
                logger.debug(f"Cache hit for question: {question[:50]}...")
                return entry
            else:
                self._record_miss()
                logger.debug(f"Cache miss for question: {question[:50]}...")
        except Exception as e:
            logger.error(f"Error getting cache: {e}")
            self._record_miss()
            
        return None
    
    def find_similar(
        self, 
        question: str, 
        embedding: Optional[List[float]] = None,
        threshold: float = 0.95
    ) -> Optional[QACacheEntry]:
        """
        查找相似问题的缓存
        
        Args:
            question: 问题文本
            embedding: 问题的向量表示（可选）
            threshold: 相似度阈值
            
        Returns:
            相似的缓存条目，如果没有找到则返回None
        """
        if not self.enabled or not embedding:
            return None
        
        try:
            # 获取所有缓存键
            all_cache_keys = self._redis.keys("qa:cache:*")
            
            best_similarity = 0.0
            best_entry = None
            
            # 遍历所有缓存条目，寻找最相似的
            for key in all_cache_keys[:1000]:
                cached_data = self._redis.get(key)
                if cached_data:
                    entry = QACacheEntry.from_json(cached_data)
                    if entry.embedding:
                        similarity = calculate_cosine_similarity(embedding, entry.embedding)
                        if similarity > best_similarity and similarity >= threshold:
                            best_similarity = similarity
                            best_entry = entry
            
            if best_entry:
                logger.debug(f"Found similar question with similarity {best_similarity:.4f}")
                # 更新命中计数
                question_hash = best_entry.question_hash
                cache_key = f"qa:cache:{question_hash}"
                self._increment_hit_count(cache_key, best_entry)
                self._record_hit()
                self._record_similar_hit()
            
            return best_entry
        except Exception as e:
            logger.error(f"Error finding similar question: {e}")
            return None
    
    def get_by_hash(self, question_hash: str) -> Optional[QACacheEntry]:
        """
        根据问题哈希查询缓存
        
        Args:
            question_hash: 问题哈希值
            
        Returns:
            缓存条目，如果不存在则返回None
        """
        if not self.enabled:
            return None
            
        cache_key = f"qa:cache:{question_hash}"
        
        try:
            cached_data = self._redis.get(cache_key)
            if cached_data:
                return QACacheEntry.from_json(cached_data)
        except Exception as e:
            logger.error(f"Error getting cache by hash: {e}")
            
        return None
    
    def get_batch(self, questions: List[str]) -> Dict[str, Optional[QACacheEntry]]:
        """
        批量查询缓存
        
        Args:
            questions: 问题列表
            
        Returns:
            字典，键为问题，值为缓存条目
        """
        results = {}
        for question in questions:
            results[question] = self.get(question)
        return results
    
    # ==================== 存储接口 ====================
    
    def set(
        self, 
        question: str, 
        answer: str, 
        sources: Optional[List[Dict[str, Any]]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        embedding: Optional[List[float]] = None
    ) -> bool:
        """
        存储问题答案到缓存
        
        Args:
            question: 问题文本
            answer: 答案文本
            sources: 答案来源列表
            metadata: 额外元数据
            embedding: 问题的向量表示
            
        Returns:
            是否存储成功
        """
        if not self.enabled:
            return False
            
        question_hash = generate_question_hash(question)
        cache_key = f"qa:cache:{question_hash}"
        
        entry = QACacheEntry(
            question_hash=question_hash,
            question=question,
            answer=answer,
            timestamp=datetime.utcnow(),
            ttl=self.ttl,
            hit_count=0,
            sources=sources or [],
            metadata=metadata,
            embedding=embedding
        )
        
        try:
            # 存储缓存数据
            self._redis.setex(cache_key, self.ttl, entry.to_json())
            
            # 更新时间索引
            timestamp_score = datetime.utcnow().timestamp()
            self._redis.zadd("qa:cache_by_time", {cache_key: timestamp_score})
            
            # 存储问题到哈希的映射
            normalized_question = normalize_question(question)
            hash_key = f"qa:question_hash:{normalized_question}"
            self._redis.setex(hash_key, self.ttl, question_hash)
            
            logger.debug(f"Cache set for question: {question[:50]}...")
            return True
        except Exception as e:
            logger.error(f"Error setting cache: {e}")
            return False
    
    def set_entry(self, entry: QACacheEntry) -> bool:
        """
        存储缓存条目
        
        Args:
            entry: 缓存条目对象
            
        Returns:
            是否存储成功
        """
        if not self.enabled:
            return False
            
        cache_key = f"qa:cache:{entry.question_hash}"
        
        try:
            self._redis.setex(cache_key, self.ttl, entry.to_json())
            
            # 更新时间索引
            timestamp_score = entry.timestamp.timestamp()
            self._redis.zadd("qa:cache_by_time", {cache_key: timestamp_score})
            
            return True
        except Exception as e:
            logger.error(f"Error setting cache entry: {e}")
            return False
    
    # ==================== 删除接口 ====================
    
    def delete(self, question: str) -> bool:
        """
        删除缓存
        
        Args:
            question: 问题文本
            
        Returns:
            是否删除成功
        """
        if not self.enabled:
            return False
            
        question_hash = generate_question_hash(question)
        cache_key = f"qa:cache:{question_hash}"
        
        try:
            # 删除缓存数据
            self._redis.delete(cache_key)
            
            # 删除时间索引
            self._redis.zrem("qa:cache_by_time", cache_key)
            
            # 删除热点问题索引
            self._redis.zrem("qa:hot_questions", cache_key)
            
            # 删除问题到哈希的映射
            normalized_question = normalize_question(question)
            hash_key = f"qa:question_hash:{normalized_question}"
            self._redis.delete(hash_key)
            
            logger.debug(f"Cache deleted for question: {question[:50]}...")
            return True
        except Exception as e:
            logger.error(f"Error deleting cache: {e}")
            return False
    
    def delete_by_hash(self, question_hash: str) -> bool:
        """
        根据哈希删除缓存
        
        Args:
            question_hash: 问题哈希值
            
        Returns:
            是否删除成功
        """
        if not self.enabled:
            return False
            
        cache_key = f"qa:cache:{question_hash}"
        
        try:
            # 先获取缓存条目以获取问题文本
            cached_data = self._redis.get(cache_key)
            if cached_data:
                entry = QACacheEntry.from_json(cached_data)
                return self.delete(entry.question)
            
            # 如果没有找到，直接删除键
            self._redis.delete(cache_key)
            self._redis.zrem("qa:cache_by_time", cache_key)
            self._redis.zrem("qa:hot_questions", cache_key)
            
            return True
        except Exception as e:
            logger.error(f"Error deleting cache by hash: {e}")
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
                "qa:cache_by_time", 
                "-inf", 
                expired_timestamp
            )
            
            # 删除过期缓存
            if expired_keys:
                self._redis.delete(*expired_keys)
                self._redis.zremrangebyscore(
                    "qa:cache_by_time", 
                    "-inf", 
                    expired_timestamp
                )
                self._redis.zremrangebyscore(
                    "qa:hot_questions",
                    "-inf",
                    0
                )
                
                # 记录过期统计
                self._record_expired(len(expired_keys))
                self._record_cleanup()
            
            logger.info(f"Clear {len(expired_keys)} expired cache entries")
            return len(expired_keys)
        except Exception as e:
            logger.error(f"Error clearing expired cache: {e}")
            return 0
    
    def clear_all(self) -> bool:
        """
        清空所有缓存
        
        Returns:
            是否清空成功
        """
        if not self.enabled:
            return False
            
        try:
            # 获取所有缓存键
            all_keys = self._redis.keys("qa:cache:*")
            all_hash_keys = self._redis.keys("qa:question_hash:*")
            
            # 删除所有缓存
            if all_keys:
                self._redis.delete(*all_keys)
            if all_hash_keys:
                self._redis.delete(*all_hash_keys)
                
            # 删除索引
            self._redis.delete("qa:cache_by_time")
            self._redis.delete("qa:hot_questions")
            
            logger.info("All cache cleared")
            return True
        except Exception as e:
            logger.error(f"Error clearing all cache: {e}")
            return False
    
    # ==================== 统计接口 ====================
    
    def get_stats(self) -> QACacheStats:
        """
        获取缓存统计信息
        
        Returns:
            缓存统计信息对象
        """
        if not self.enabled:
            return QACacheStats(
                total_entries=0,
                total_hits=0,
                total_misses=0,
                similar_hits=0,
                hit_rate=0.0,
                expired_entries=0,
                cleanup_count=0
            )
            
        try:
            # 获取总条目数
            total_entries = self._redis.zcard("qa:cache_by_time")
            
            # 获取全局统计
            stats_data = self._redis.get("qa:stats:global")
            if stats_data:
                stats = json.loads(stats_data)
                total_hits = stats.get("total_hits", 0)
                total_misses = stats.get("total_misses", 0)
                similar_hits = stats.get("similar_hits", 0)
                expired_entries = stats.get("expired_entries", 0)
                cleanup_count = stats.get("cleanup_count", 0)
            else:
                total_hits = 0
                total_misses = 0
                similar_hits = 0
                expired_entries = 0
                cleanup_count = 0
            
            # 计算命中率
            total_requests = total_hits + total_misses
            hit_rate = (total_hits / total_requests * 100) if total_requests > 0 else 0.0
            
            return QACacheStats(
                total_entries=total_entries,
                total_hits=total_hits,
                total_misses=total_misses,
                similar_hits=similar_hits,
                hit_rate=round(hit_rate, 2),
                expired_entries=expired_entries,
                cleanup_count=cleanup_count
            )
        except Exception as e:
            logger.error(f"Error getting stats: {e}")
            return QACacheStats(
                total_entries=0,
                total_hits=0,
                total_misses=0,
                similar_hits=0,
                hit_rate=0.0,
                expired_entries=0,
                cleanup_count=0
            )
    
    def _record_hit(self) -> None:
        """记录一次缓存命中"""
        if not self.enabled:
            return
            
        try:
            # 更新全局统计
            stats_data = self._redis.get("qa:stats:global")
            if stats_data:
                stats = json.loads(stats_data)
                stats["total_hits"] = stats.get("total_hits", 0) + 1
            else:
                stats = {"total_hits": 1, "total_misses": 0, "similar_hits": 0}
            
            self._redis.set("qa:stats:global", json.dumps(stats))
        except Exception as e:
            logger.warning(f"Error recording hit: {e}")
    
    def _record_miss(self) -> None:
        """记录一次缓存未命中"""
        if not self.enabled:
            return
            
        try:
            # 更新全局统计
            stats_data = self._redis.get("qa:stats:global")
            if stats_data:
                stats = json.loads(stats_data)
                stats["total_misses"] = stats.get("total_misses", 0) + 1
            else:
                stats = {"total_hits": 0, "total_misses": 1, "similar_hits": 0}
            
            self._redis.set("qa:stats:global", json.dumps(stats))
        except Exception as e:
            logger.warning(f"Error recording miss: {e}")
    
    def _record_similar_hit(self) -> None:
        """记录一次相似匹配命中"""
        if not self.enabled:
            return
            
        try:
            # 更新全局统计
            stats_data = self._redis.get("qa:stats:global")
            if stats_data:
                stats = json.loads(stats_data)
                stats["similar_hits"] = stats.get("similar_hits", 0) + 1
            else:
                stats = {"total_hits": 0, "total_misses": 0, "similar_hits": 1}
            
            self._redis.set("qa:stats:global", json.dumps(stats))
        except Exception as e:
            logger.warning(f"Error recording similar hit: {e}")
    
    def _record_expired(self, count: int = 1) -> None:
        """记录过期缓存条目"""
        if not self.enabled:
            return
            
        try:
            stats_data = self._redis.get("qa:stats:global")
            if stats_data:
                stats = json.loads(stats_data)
                stats["expired_entries"] = stats.get("expired_entries", 0) + count
            else:
                stats = {"total_hits": 0, "total_misses": 0, "similar_hits": 0, "expired_entries": count, "cleanup_count": 0}
            
            self._redis.set("qa:stats:global", json.dumps(stats))
        except Exception as e:
            logger.warning(f"Error recording expired entries: {e}")
    
    def _record_cleanup(self) -> None:
        """记录一次缓存清理"""
        if not self.enabled:
            return
            
        try:
            stats_data = self._redis.get("qa:stats:global")
            if stats_data:
                stats = json.loads(stats_data)
                stats["cleanup_count"] = stats.get("cleanup_count", 0) + 1
            else:
                stats = {"total_hits": 0, "total_misses": 0, "similar_hits": 0, "expired_entries": 0, "cleanup_count": 1}
            
            self._redis.set("qa:stats:global", json.dumps(stats))
        except Exception as e:
            logger.warning(f"Error recording cleanup: {e}")
    
    def _increment_hit_count(self, cache_key: str, entry: QACacheEntry) -> None:
        """
        内部方法：增加命中计数
        
        Args:
            cache_key: 缓存键
            entry: 缓存条目
        """
        try:
            entry.hit_count += 1
            self._redis.setex(cache_key, self.ttl, entry.to_json())
            
            # 更新热点问题排序
            self._redis.zadd("qa:hot_questions", {cache_key: entry.hit_count})
        except Exception as e:
            logger.warning(f"Error incrementing hit count: {e}")
    
    def get_hot_questions(self, limit: int = 10) -> List[QACacheEntry]:
        """
        获取热点问题
        
        Args:
            limit: 返回数量限制
            
        Returns:
            热点问题列表
        """
        if not self.enabled:
            return []
            
        try:
            # 获取命中次数最高的缓存键
            hot_keys = self._redis.zrevrange("qa:hot_questions", 0, limit - 1)
            
            # 获取缓存条目
            hot_entries = []
            for key in hot_keys:
                cached_data = self._redis.get(key)
                if cached_data:
                    hot_entries.append(QACacheEntry.from_json(cached_data))
                    
            return hot_entries
        except Exception as e:
            logger.error(f"Error getting hot questions: {e}")
            return []
    
    def is_enabled(self) -> bool:
        """
        检查缓存是否启用
        
        Returns:
            是否启用
        """
        return self.enabled


# ==================== 全局实例 ====================

_cache_manager: Optional[QACacheManager] = None


def get_cache_manager() -> QACacheManager:
    """
    获取全局缓存管理器实例
    
    Returns:
        QACacheManager实例
    """
    global _cache_manager
    if _cache_manager is None:
        redis_url = settings.REDIS_URL
        ttl = settings.QA_CACHE_TTL_SECONDS
        _cache_manager = QACacheManager(redis_url=redis_url, ttl=ttl)
    return _cache_manager


async def cache_cleanup_task(interval_seconds: int = 3600):
    """
    定期清理过期缓存的后台任务
    
    Args:
        interval_seconds: 清理间隔（秒），默认1小时
    """
    logger.info(f"Starting QA cache cleanup task with interval {interval_seconds}s")
    
    while True:
        try:
            await asyncio.sleep(interval_seconds)
            
            cache_manager = get_cache_manager()
            if cache_manager.is_enabled():
                cleared_count = cache_manager.clear_expired()
                if cleared_count > 0:
                    logger.info(f"[QA Cache Cleanup] Cleared {cleared_count} expired entries")
                else:
                    logger.debug("[QA Cache Cleanup] No expired entries found")
                    
        except Exception as e:
            logger.error(f"Error in QA cache cleanup task: {e}", exc_info=True)
            await asyncio.sleep(60)