"""
缓存过期策略单元测试
测试问题级缓存和向量缓存的过期策略
"""
import pytest
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

from services.qa.cache import QACacheEntry, QACacheStats, QACacheManager
from services.qa.vector_cache import VectorCacheEntry, VectorCacheStats, VectorCacheManager


class TestQACacheEntry:
    """测试问答缓存条目"""
    
    def test_is_expired_false(self):
        """测试未过期的缓存条目"""
        entry = QACacheEntry(
            question_hash="test123",
            question="测试问题",
            answer="测试答案",
            timestamp=datetime.utcnow(),
            ttl=3600
        )
        assert not entry.is_expired()
    
    def test_is_expired_true(self):
        """测试已过期的缓存条目"""
        entry = QACacheEntry(
            question_hash="test123",
            question="测试问题",
            answer="测试答案",
            timestamp=datetime.utcnow() - timedelta(seconds=7200),
            ttl=3600
        )
        assert entry.is_expired()
    
    def test_get_remaining_ttl(self):
        """测试获取剩余TTL"""
        entry = QACacheEntry(
            question_hash="test123",
            question="测试问题",
            answer="测试答案",
            timestamp=datetime.utcnow() - timedelta(seconds=1800),
            ttl=3600
        )
        remaining = entry.get_remaining_ttl()
        assert 1700 < remaining < 1900
    
    def test_get_remaining_ttl_expired(self):
        """测试过期条目的剩余TTL为0"""
        entry = QACacheEntry(
            question_hash="test123",
            question="测试问题",
            answer="测试答案",
            timestamp=datetime.utcnow() - timedelta(seconds=7200),
            ttl=3600
        )
        assert entry.get_remaining_ttl() == 0
    
    def test_to_dict_includes_ttl(self):
        """测试to_dict包含ttl字段"""
        entry = QACacheEntry(
            question_hash="test123",
            question="测试问题",
            answer="测试答案",
            timestamp=datetime.utcnow(),
            ttl=86400
        )
        data = entry.to_dict()
        assert "ttl" in data
        assert data["ttl"] == 86400
    
    def test_from_dict_with_ttl(self):
        """测试from_dict读取ttl字段"""
        data = {
            "question_hash": "test123",
            "question": "测试问题",
            "answer": "测试答案",
            "timestamp": datetime.utcnow().isoformat(),
            "ttl": 7200
        }
        entry = QACacheEntry.from_dict(data)
        assert entry.ttl == 7200
    
    def test_from_dict_default_ttl(self):
        """测试from_dict使用默认ttl"""
        data = {
            "question_hash": "test123",
            "question": "测试问题",
            "answer": "测试答案",
            "timestamp": datetime.utcnow().isoformat()
        }
        entry = QACacheEntry.from_dict(data)
        assert entry.ttl == 86400


class TestQACacheStats:
    """测试问答缓存统计"""
    
    def test_default_expired_entries(self):
        """测试默认过期条目数为0"""
        stats = QACacheStats(
            total_entries=10,
            total_hits=5,
            total_misses=5,
            hit_rate=50.0
        )
        assert stats.expired_entries == 0
        assert stats.cleanup_count == 0
    
    def test_to_dict_includes_expiration_stats(self):
        """测试to_dict包含过期统计"""
        stats = QACacheStats(
            total_entries=10,
            total_hits=5,
            total_misses=5,
            hit_rate=50.0,
            expired_entries=3,
            cleanup_count=2
        )
        data = stats.to_dict()
        assert data["expired_entries"] == 3
        assert data["cleanup_count"] == 2


class TestVectorCacheEntry:
    """测试向量缓存条目"""
    
    def test_is_expired_false(self):
        """测试未过期的缓存条目"""
        entry = VectorCacheEntry(
            question_hash="test123",
            embedding=[0.1, 0.2, 0.3],
            embedding_model="test-model",
            embedding_dimension=3,
            timestamp=datetime.utcnow(),
            ttl=3600
        )
        assert not entry.is_expired()
    
    def test_is_expired_true(self):
        """测试已过期的缓存条目"""
        entry = VectorCacheEntry(
            question_hash="test123",
            embedding=[0.1, 0.2, 0.3],
            embedding_model="test-model",
            embedding_dimension=3,
            timestamp=datetime.utcnow() - timedelta(seconds=7200),
            ttl=3600
        )
        assert entry.is_expired()
    
    def test_get_remaining_ttl(self):
        """测试获取剩余TTL"""
        entry = VectorCacheEntry(
            question_hash="test123",
            embedding=[0.1, 0.2, 0.3],
            embedding_model="test-model",
            embedding_dimension=3,
            timestamp=datetime.utcnow() - timedelta(seconds=1800),
            ttl=3600
        )
        remaining = entry.get_remaining_ttl()
        assert 1700 < remaining < 1900
    
    def test_get_remaining_ttl_expired(self):
        """测试过期条目的剩余TTL为0"""
        entry = VectorCacheEntry(
            question_hash="test123",
            embedding=[0.1, 0.2, 0.3],
            embedding_model="test-model",
            embedding_dimension=3,
            timestamp=datetime.utcnow() - timedelta(seconds=7200),
            ttl=3600
        )
        assert entry.get_remaining_ttl() == 0


class TestVectorCacheStats:
    """测试向量缓存统计"""
    
    def test_default_expired_entries(self):
        """测试默认过期条目数为0"""
        stats = VectorCacheStats(
            total_entries=10,
            total_vectors_cached=10,
            total_accesses=20,
            cache_hits=10,
            cache_misses=10,
            hit_rate=50.0
        )
        assert stats.expired_entries == 0
        assert stats.cleanup_count == 0
    
    def test_to_dict_includes_expiration_stats(self):
        """测试to_dict包含过期统计"""
        stats = VectorCacheStats(
            total_entries=10,
            total_vectors_cached=10,
            total_accesses=20,
            cache_hits=10,
            cache_misses=10,
            hit_rate=50.0,
            expired_entries=5,
            cleanup_count=3
        )
        data = stats.to_dict()
        assert data["expired_entries"] == 5
        assert data["cleanup_count"] == 3


class TestQACacheManagerExpiration:
    """测试问答缓存管理器的过期功能"""
    
    def test_get_expired_entry_returns_none(self):
        """测试查询过期条目返回None"""
        manager = QACacheManager(ttl=3600)
        manager.enabled = True
        
        mock_redis = MagicMock()
        manager._redis = mock_redis
        
        expired_entry = QACacheEntry(
            question_hash="abc123",
            question="测试问题",
            answer="测试答案",
            timestamp=datetime.utcnow() - timedelta(seconds=7200),
            ttl=3600
        )
        mock_redis.get.return_value = expired_entry.to_json()
        
        result = manager.get("测试问题")
        
        assert result is None
        mock_redis.delete.assert_called()
    
    def test_get_non_expired_entry_returns_entry(self):
        """测试查询未过期条目返回条目"""
        manager = QACacheManager(ttl=3600)
        manager.enabled = True
        
        mock_redis = MagicMock()
        manager._redis = mock_redis
        
        valid_entry = QACacheEntry(
            question_hash="abc123",
            question="测试问题",
            answer="测试答案",
            timestamp=datetime.utcnow(),
            ttl=3600
        )
        mock_redis.get.return_value = valid_entry.to_json()
        
        result = manager.get("测试问题")
        
        assert result is not None
        assert result.question == "测试问题"
    
    def test_set_sets_ttl(self):
        """测试set方法设置ttl"""
        manager = QACacheManager(ttl=86400)
        manager.enabled = True
        
        mock_redis = MagicMock()
        manager._redis = mock_redis
        
        manager.set("测试问题", "测试答案")
        
        call_args = mock_redis.setex.call_args
        assert call_args[0][1] == 86400
    
    def test_clear_expired_returns_count(self):
        """测试clear_expired返回清理数量"""
        manager = QACacheManager(ttl=3600)
        manager.enabled = True
        
        mock_redis = MagicMock()
        manager._redis = mock_redis
        
        expired_keys = ["qa:cache:key1", "qa:cache:key2", "qa:cache:key3"]
        mock_redis.zrangebyscore.return_value = expired_keys
        
        result = manager.clear_expired()
        
        assert result == 3
        mock_redis.delete.assert_called_once()


class TestVectorCacheManagerExpiration:
    """测试向量缓存管理器的过期功能"""
    
    def test_get_expired_entry_returns_none(self):
        """测试查询过期条目返回None"""
        manager = VectorCacheManager(ttl=3600, model_name="test-model", dimension=3)
        manager.enabled = True
        
        mock_redis = MagicMock()
        manager._redis = mock_redis
        
        expired_entry = VectorCacheEntry(
            question_hash="abc123",
            embedding=[0.1, 0.2, 0.3],
            embedding_model="test-model",
            embedding_dimension=3,
            timestamp=datetime.utcnow() - timedelta(seconds=7200),
            ttl=3600
        )
        mock_redis.get.return_value = expired_entry.to_json().encode('utf-8')
        
        result = manager.get("测试问题")
        
        assert result is None
        mock_redis.delete.assert_called()
    
    def test_get_non_expired_entry_returns_entry(self):
        """测试查询未过期条目返回条目"""
        manager = VectorCacheManager(ttl=3600, model_name="test-model", dimension=3)
        manager.enabled = True
        
        mock_redis = MagicMock()
        manager._redis = mock_redis
        
        valid_entry = VectorCacheEntry(
            question_hash="abc123",
            embedding=[0.1, 0.2, 0.3],
            embedding_model="test-model",
            embedding_dimension=3,
            timestamp=datetime.utcnow(),
            ttl=3600
        )
        mock_redis.get.return_value = valid_entry.to_json().encode('utf-8')
        
        result = manager.get("测试问题")
        
        assert result is not None
        assert result.embedding == [0.1, 0.2, 0.3]
    
    def test_set_sets_ttl(self):
        """测试set方法设置ttl"""
        manager = VectorCacheManager(ttl=86400, model_name="test-model", dimension=3)
        manager.enabled = True
        
        mock_redis = MagicMock()
        manager._redis = mock_redis
        
        manager.set("测试问题", [0.1, 0.2, 0.3])
        
        call_args = mock_redis.setex.call_args
        assert call_args[0][1] == 86400
    
    def test_clear_expired_returns_count(self):
        """测试clear_expired返回清理数量"""
        manager = VectorCacheManager(ttl=3600, model_name="test-model", dimension=3)
        manager.enabled = True
        
        mock_redis = MagicMock()
        manager._redis = mock_redis
        
        expired_keys = [b"qa:embedding:key1", b"qa:embedding:key2"]
        mock_redis.zrangebyscore.return_value = expired_keys
        mock_redis.get.return_value = None
        
        result = manager.clear_expired()
        
        assert result == 2
