"""
QA缓存相似匹配功能单元测试

测试相似问题匹配逻辑，包括：
- 余弦相似度计算
- find_similar 方法
- 相似度阈值判断
- similar_hits 统计
"""

import pytest
import numpy as np
from unittest.mock import MagicMock, patch
from datetime import datetime

from services.qa.cache import (
    QACacheManager,
    QACacheEntry,
    QACacheStats,
    calculate_cosine_similarity,
    generate_question_hash,
    normalize_question,
)


class TestCosineSimilarity:
    """余弦相似度计算测试"""

    def test_identical_vectors(self):
        """测试相同向量的相似度应为1.0"""
        vec = [1.0, 2.0, 3.0]
        similarity = calculate_cosine_similarity(vec, vec)
        assert abs(similarity - 1.0) < 1e-6

    def test_opposite_vectors(self):
        """测试相反向量的相似度应为-1.0"""
        vec1 = [1.0, 0.0, 0.0]
        vec2 = [-1.0, 0.0, 0.0]
        similarity = calculate_cosine_similarity(vec1, vec2)
        assert abs(similarity - (-1.0)) < 1e-6

    def test_orthogonal_vectors(self):
        """测试正交向量的相似度应为0.0"""
        vec1 = [1.0, 0.0, 0.0]
        vec2 = [0.0, 1.0, 0.0]
        similarity = calculate_cosine_similarity(vec1, vec2)
        assert abs(similarity - 0.0) < 1e-6

    def test_empty_vectors(self):
        """测试空向量的情况"""
        similarity = calculate_cosine_similarity([], [1.0, 2.0])
        assert similarity == 0.0

        similarity = calculate_cosine_similarity([1.0, 2.0], [])
        assert similarity == 0.0

    def test_zero_vectors(self):
        """测试零向量的情况"""
        vec1 = [0.0, 0.0, 0.0]
        vec2 = [1.0, 2.0, 3.0]
        similarity = calculate_cosine_similarity(vec1, vec2)
        assert similarity == 0.0

    def test_similar_vectors_high_similarity(self):
        """测试高度相似的向量"""
        vec1 = [1.0, 2.0, 3.0, 4.0]
        vec2 = [1.0, 2.0, 3.0, 4.1]
        similarity = calculate_cosine_similarity(vec1, vec2)
        assert similarity > 0.95

    def test_different_vectors_low_similarity(self):
        """测试差异较大的向量"""
        vec1 = [1.0, 0.0, 0.0, 0.0]
        vec2 = [0.0, 0.0, 0.0, 1.0]
        similarity = calculate_cosine_similarity(vec1, vec2)
        assert similarity < 0.5


class TestQACacheEntry:
    """QACacheEntry 数据模型测试"""

    def test_create_entry(self):
        """测试创建缓存条目"""
        entry = QACacheEntry(
            question_hash="abc123",
            question="什么是机器学习？",
            answer="机器学习是人工智能的一个分支",
            timestamp=datetime.utcnow(),
            hit_count=0,
            embedding=[0.1, 0.2, 0.3],
        )
        assert entry.question_hash == "abc123"
        assert entry.question == "什么是机器学习？"
        assert entry.embedding == [0.1, 0.2, 0.3]

    def test_to_dict_and_from_dict(self):
        """测试字典序列化和反序列化"""
        entry = QACacheEntry(
            question_hash="abc123",
            question="什么是机器学习？",
            answer="机器学习是人工智能的一个分支",
            timestamp=datetime.utcnow(),
            hit_count=5,
            embedding=[0.1, 0.2, 0.3],
        )
        data = entry.to_dict()
        restored = QACacheEntry.from_dict(data)
        assert restored.question_hash == entry.question_hash
        assert restored.question == entry.question
        assert restored.answer == entry.answer
        assert restored.hit_count == entry.hit_count
        assert restored.embedding == entry.embedding

    def test_to_json_and_from_json(self):
        """测试JSON序列化和反序列化"""
        entry = QACacheEntry(
            question_hash="abc123",
            question="什么是机器学习？",
            answer="机器学习是人工智能的一个分支",
            timestamp=datetime.utcnow(),
            hit_count=3,
            embedding=[0.1, 0.2, 0.3],
        )
        json_str = entry.to_json()
        restored = QACacheEntry.from_json(json_str)
        assert restored.question_hash == entry.question_hash
        assert restored.question == entry.question
        assert restored.embedding == entry.embedding


class TestQACacheStats:
    """QACacheStats 数据模型测试"""

    def test_create_stats(self):
        """测试创建统计信息"""
        stats = QACacheStats(
            total_entries=100,
            total_hits=50,
            total_misses=50,
            similar_hits=10,
            hit_rate=50.0,
        )
        assert stats.total_entries == 100
        assert stats.total_hits == 50
        assert stats.similar_hits == 10

    def test_to_dict(self):
        """测试转换为字典"""
        stats = QACacheStats(
            total_entries=100,
            total_hits=50,
            total_misses=50,
            similar_hits=10,
            hit_rate=50.0,
        )
        data = stats.to_dict()
        assert data["total_entries"] == 100
        assert data["similar_hits"] == 10


class TestHelperFunctions:
    """辅助函数测试"""

    def test_generate_question_hash(self):
        """测试生成问题哈希"""
        hash1 = generate_question_hash("什么是机器学习？")
        hash2 = generate_question_hash("什么是机器学习？")
        hash3 = generate_question_hash("什么是深度学习？")
        
        assert hash1 == hash2
        assert hash1 != hash3
        assert len(hash1) == 16

    def test_normalize_question(self):
        """测试问题规范化"""
        assert normalize_question("  Hello   World  ") == "hello world"
        assert normalize_question("HELLO") == "hello"
        assert normalize_question("  多个   空格  ") == "多个 空格"


class TestFindSimilar:
    """相似匹配功能测试"""

    def _create_mock_redis(self):
        """创建模拟的Redis客户端"""
        mock_redis = MagicMock()
        mock_redis.ping.return_value = True
        
        # 存储缓存数据的字典
        cache_data = {}
        
        def mock_get(key):
            return cache_data.get(key)
        
        def mock_setex(key, ttl, value):
            cache_data[key] = value
        
        def mock_keys(pattern):
            return list(cache_data.keys())
        
        def mock_zadd(key, mapping):
            pass
        
        def mock_zcard(key):
            return len(cache_data)
        
        mock_redis.get.side_effect = mock_get
        mock_redis.setex.side_effect = mock_setex
        mock_redis.keys.side_effect = mock_keys
        mock_redis.zadd.side_effect = mock_zadd
        mock_redis.zcard.side_effect = mock_zcard
        
        return mock_redis, cache_data

    def test_find_similar_high_similarity(self):
        """测试找到高度相似的问题"""
        mock_redis, cache_data = self._create_mock_redis()
        
        with patch('services.qa.cache.settings') as mock_settings:
            mock_settings.REDIS_URL = "redis://localhost:6379/0"
            mock_settings.ENABLE_REDIS_CACHE = True
            mock_settings.CACHE_TTL = 86400
            
            with patch('services.qa.cache.redis.from_url', return_value=mock_redis):
                manager = QACacheManager()
                
                # 创建一个基准向量
                base_embedding = [1.0, 0.9, 0.8, 0.7]
                
                # 存储一个缓存条目
                entry = QACacheEntry(
                    question_hash=generate_question_hash("什么是机器学习？"),
                    question="什么是机器学习？",
                    answer="机器学习是人工智能的一个分支",
                    timestamp=datetime.utcnow(),
                    hit_count=0,
                    embedding=base_embedding,
                )
                cache_key = f"qa:cache:{entry.question_hash}"
                cache_data[cache_key] = entry.to_json()
                
                # 使用非常相似的向量进行搜索（相似度>0.95）
                similar_embedding = [1.0, 0.9, 0.8, 0.71]
                result = manager.find_similar(
                    question="机器学习是什么？",
                    embedding=similar_embedding,
                    threshold=0.95
                )
                
                assert result is not None
                assert result.question == "什么是机器学习？"
                assert result.answer == "机器学习是人工智能的一个分支"

    def test_find_similar_low_similarity(self):
        """测试相似度低于阈值时不返回结果"""
        mock_redis, cache_data = self._create_mock_redis()
        
        with patch('services.qa.cache.settings') as mock_settings:
            mock_settings.REDIS_URL = "redis://localhost:6379/0"
            mock_settings.ENABLE_REDIS_CACHE = True
            mock_settings.CACHE_TTL = 86400
            
            with patch('services.qa.cache.redis.from_url', return_value=mock_redis):
                manager = QACacheManager()
                
                # 存储一个缓存条目
                entry = QACacheEntry(
                    question_hash=generate_question_hash("什么是机器学习？"),
                    question="什么是机器学习？",
                    answer="机器学习是人工智能的一个分支",
                    timestamp=datetime.utcnow(),
                    hit_count=0,
                    embedding=[1.0, 0.0, 0.0, 0.0],
                )
                cache_key = f"qa:cache:{entry.question_hash}"
                cache_data[cache_key] = entry.to_json()
                
                # 使用完全不同的向量进行搜索
                result = manager.find_similar(
                    question="今天天气怎么样？",
                    embedding=[0.0, 0.0, 0.0, 1.0],
                    threshold=0.95
                )
                
                assert result is None

    def test_find_similar_returns_best_match(self):
        """测试返回最相似的匹配（多个候选时）"""
        mock_redis, cache_data = self._create_mock_redis()
        
        with patch('services.qa.cache.settings') as mock_settings:
            mock_settings.REDIS_URL = "redis://localhost:6379/0"
            mock_settings.ENABLE_REDIS_CACHE = True
            mock_settings.CACHE_TTL = 86400
            
            with patch('services.qa.cache.redis.from_url', return_value=mock_redis):
                manager = QACacheManager()
                
                # 存储多个缓存条目
                entries = [
                    QACacheEntry(
                        question_hash=generate_question_hash("问题A"),
                        question="问题A",
                        answer="答案A",
                        timestamp=datetime.utcnow(),
                        embedding=[1.0, 0.9, 0.8, 0.7],
                    ),
                    QACacheEntry(
                        question_hash=generate_question_hash("问题B"),
                        question="问题B",
                        answer="答案B",
                        timestamp=datetime.utcnow(),
                        embedding=[1.0, 0.5, 0.3, 0.1],
                    ),
                ]
                
                for entry in entries:
                    cache_key = f"qa:cache:{entry.question_hash}"
                    cache_data[cache_key] = entry.to_json()
                
                # 使用与问题A更相似的向量搜索
                query_embedding = [1.0, 0.9, 0.8, 0.71]
                result = manager.find_similar(
                    question="查询问题",
                    embedding=query_embedding,
                    threshold=0.9
                )
                
                assert result is not None
                assert result.question == "问题A"

    def test_find_similar_no_embedding_in_cache(self):
        """测试缓存条目没有embedding时的处理"""
        mock_redis, cache_data = self._create_mock_redis()
        
        with patch('services.qa.cache.settings') as mock_settings:
            mock_settings.REDIS_URL = "redis://localhost:6379/0"
            mock_settings.ENABLE_REDIS_CACHE = True
            mock_settings.CACHE_TTL = 86400
            
            with patch('services.qa.cache.redis.from_url', return_value=mock_redis):
                manager = QACacheManager()
                
                # 存储没有embedding的缓存条目
                entry = QACacheEntry(
                    question_hash=generate_question_hash("什么是机器学习？"),
                    question="什么是机器学习？",
                    answer="机器学习是人工智能的一个分支",
                    timestamp=datetime.utcnow(),
                    embedding=None,
                )
                cache_key = f"qa:cache:{entry.question_hash}"
                cache_data[cache_key] = entry.to_json()
                
                # 搜索
                result = manager.find_similar(
                    question="查询问题",
                    embedding=[1.0, 0.9, 0.8, 0.7],
                    threshold=0.95
                )
                
                assert result is None

    def test_find_similar_empty_cache(self):
        """测试空缓存时返回None"""
        mock_redis, cache_data = self._create_mock_redis()
        
        with patch('services.qa.cache.settings') as mock_settings:
            mock_settings.REDIS_URL = "redis://localhost:6379/0"
            mock_settings.ENABLE_REDIS_CACHE = True
            mock_settings.CACHE_TTL = 86400
            
            with patch('services.qa.cache.redis.from_url', return_value=mock_redis):
                manager = QACacheManager()
                
                result = manager.find_similar(
                    question="查询问题",
                    embedding=[1.0, 0.9, 0.8, 0.7],
                    threshold=0.95
                )
                
                assert result is None

    def test_find_similar_no_input_embedding(self):
        """测试没有输入embedding时返回None"""
        mock_redis, cache_data = self._create_mock_redis()
        
        with patch('services.qa.cache.settings') as mock_settings:
            mock_settings.REDIS_URL = "redis://localhost:6379/0"
            mock_settings.ENABLE_REDIS_CACHE = True
            mock_settings.CACHE_TTL = 86400
            
            with patch('services.qa.cache.redis.from_url', return_value=mock_redis):
                manager = QACacheManager()
                
                result = manager.find_similar(
                    question="查询问题",
                    embedding=None,
                    threshold=0.95
                )
                
                assert result is None

    def test_find_similar_disabled_cache(self):
        """测试缓存禁用时返回None"""
        with patch('services.qa.cache.settings') as mock_settings:
            mock_settings.REDIS_URL = None
            mock_settings.ENABLE_REDIS_CACHE = False
            mock_settings.CACHE_TTL = 86400
            
            manager = QACacheManager()
            assert manager.enabled is False
            
            result = manager.find_similar(
                question="查询问题",
                embedding=[1.0, 0.9, 0.8, 0.7],
                threshold=0.95
            )
            
            assert result is None

    def test_find_similar_custom_threshold(self):
        """测试自定义相似度阈值"""
        mock_redis, cache_data = self._create_mock_redis()
        
        with patch('services.qa.cache.settings') as mock_settings:
            mock_settings.REDIS_URL = "redis://localhost:6379/0"
            mock_settings.ENABLE_REDIS_CACHE = True
            mock_settings.CACHE_TTL = 86400
            
            with patch('services.qa.cache.redis.from_url', return_value=mock_redis):
                manager = QACacheManager()
                
                # 存储一个缓存条目
                entry = QACacheEntry(
                    question_hash=generate_question_hash("问题A"),
                    question="问题A",
                    answer="答案A",
                    timestamp=datetime.utcnow(),
                    embedding=[1.0, 0.8, 0.6, 0.4],
                )
                cache_key = f"qa:cache:{entry.question_hash}"
                cache_data[cache_key] = entry.to_json()
                
                # 使用较低阈值应该能匹配
                query_embedding = [1.0, 0.7, 0.5, 0.3]
                
                # 高阈值不匹配
                result_high = manager.find_similar(
                    question="查询问题",
                    embedding=query_embedding,
                    threshold=0.99
                )
                assert result_high is None
                
                # 低阈值能匹配
                result_low = manager.find_similar(
                    question="查询问题",
                    embedding=query_embedding,
                    threshold=0.9
                )
                assert result_low is not None


class TestSimilarHitsStats:
    """相似匹配统计测试"""

    def _create_mock_redis(self):
        """创建模拟的Redis客户端"""
        mock_redis = MagicMock()
        mock_redis.ping.return_value = True
        
        cache_data = {}
        stats_data = {}
        
        def mock_get(key):
            if key.startswith("qa:stats:"):
                return stats_data.get(key)
            return cache_data.get(key)
        
        def mock_setex(key, ttl, value):
            cache_data[key] = value
        
        def mock_set(key, value):
            stats_data[key] = value
        
        def mock_keys(pattern):
            if pattern == "qa:cache:*":
                return list(cache_data.keys())
            return []
        
        def mock_zadd(key, mapping):
            pass
        
        def mock_zcard(key):
            if key == "qa:cache_by_time":
                return len(cache_data)
            return 0
        
        mock_redis.get.side_effect = mock_get
        mock_redis.setex.side_effect = mock_setex
        mock_redis.set.side_effect = mock_set
        mock_redis.keys.side_effect = mock_keys
        mock_redis.zadd.side_effect = mock_zadd
        mock_redis.zcard.side_effect = mock_zcard
        
        return mock_redis, cache_data, stats_data

    def test_similar_hits_increments_on_match(self):
        """测试相似匹配成功时similar_hits递增"""
        mock_redis, cache_data, stats_data = self._create_mock_redis()
        
        with patch('services.qa.cache.settings') as mock_settings:
            mock_settings.REDIS_URL = "redis://localhost:6379/0"
            mock_settings.ENABLE_REDIS_CACHE = True
            mock_settings.CACHE_TTL = 86400
            
            with patch('services.qa.cache.redis.from_url', return_value=mock_redis):
                manager = QACacheManager()
                
                # 存储一个缓存条目
                base_embedding = [1.0, 0.9, 0.8, 0.7]
                entry = QACacheEntry(
                    question_hash=generate_question_hash("问题A"),
                    question="问题A",
                    answer="答案A",
                    timestamp=datetime.utcnow(),
                    embedding=base_embedding,
                )
                cache_key = f"qa:cache:{entry.question_hash}"
                cache_data[cache_key] = entry.to_json()
                
                # 初始统计
                initial_stats = manager.get_stats()
                initial_similar_hits = initial_stats.similar_hits
                
                # 执行相似匹配
                similar_embedding = [1.0, 0.9, 0.8, 0.71]
                result = manager.find_similar(
                    question="查询问题",
                    embedding=similar_embedding,
                    threshold=0.95
                )
                
                # 验证匹配成功
                assert result is not None
                
                # 验证similar_hits递增
                stats_after = manager.get_stats()
                assert stats_after.similar_hits == initial_similar_hits + 1

    def test_similar_hits_not_increments_on_miss(self):
        """测试相似匹配失败时similar_hits不递增"""
        mock_redis, cache_data, stats_data = self._create_mock_redis()
        
        with patch('services.qa.cache.settings') as mock_settings:
            mock_settings.REDIS_URL = "redis://localhost:6379/0"
            mock_settings.ENABLE_REDIS_CACHE = True
            mock_settings.CACHE_TTL = 86400
            
            with patch('services.qa.cache.redis.from_url', return_value=mock_redis):
                manager = QACacheManager()
                
                # 存储一个缓存条目
                entry = QACacheEntry(
                    question_hash=generate_question_hash("问题A"),
                    question="问题A",
                    answer="答案A",
                    timestamp=datetime.utcnow(),
                    embedding=[1.0, 0.0, 0.0, 0.0],
                )
                cache_key = f"qa:cache:{entry.question_hash}"
                cache_data[cache_key] = entry.to_json()
                
                # 初始统计
                initial_stats = manager.get_stats()
                initial_similar_hits = initial_stats.similar_hits
                
                # 执行相似匹配（不匹配）
                result = manager.find_similar(
                    question="查询问题",
                    embedding=[0.0, 0.0, 0.0, 1.0],
                    threshold=0.95
                )
                
                # 验证匹配失败
                assert result is None
                
                # 验证similar_hits不递增
                stats_after = manager.get_stats()
                assert stats_after.similar_hits == initial_similar_hits


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
