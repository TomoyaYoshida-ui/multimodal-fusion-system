"""
单元测试 - QA Reranker Service

测试基于 Cross-Encoder 的学习型重排序功能

Requirements: 5.2
"""

import pytest
from typing import List, Dict, Any
from unittest.mock import Mock, MagicMock, patch
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from services.qa.reranker import (
    RerankerInterface,
    CrossEncoderReranker,
    SimpleReranker,
    HybridReranker,
    RerankResult,
    RerankerError,
    get_reranker,
    get_default_reranker
)


class TestRerankResult:
    """测试重排序结果数据结构"""
    
    def test_rerank_result_creation(self):
        """测试创建重排序结果"""
        result = RerankResult(
            index=1,
            score=0.95,
            content="test content",
            metadata={"file_id": "test123"}
        )
        
        assert result.index == 1
        assert result.score == 0.95
        assert result.content == "test content"
        assert result.metadata["file_id"] == "test123"
    
    def test_rerank_result_to_dict(self):
        """测试转换为字典"""
        result = RerankResult(
            index=2,
            score=0.88,
            content="sample",
            metadata={"source": "api"}
        )
        
        data = result.to_dict()
        
        assert data["index"] == 2
        assert data["score"] == 0.88
        assert data["content"] == "sample"
        assert data["metadata"]["source"] == "api"
    
    def test_rerank_result_optional_fields(self):
        """测试可选字段"""
        result = RerankResult(index=0, score=1.0)
        
        assert result.content is None
        assert result.metadata is None


class TestSimpleReranker:
    """测试简单重排序器"""
    
    def setup_method(self):
        """每个测试方法前的设置"""
        self.reranker = SimpleReranker()
    
    def test_compute_scores_empty_documents(self):
        """测试空文档列表"""
        scores = self.reranker.compute_scores("test query", [])
        assert scores == []
    
    def test_compute_scores_basic_matching(self):
        """测试基础关键词匹配"""
        query = "machine learning algorithms"
        documents = [
            "machine learning is a subset of AI",
            "deep learning algorithms are powerful",
            "weather forecasting is unrelated"
        ]
        
        scores = self.reranker.compute_scores(query, documents)
        
        # 第一个文档应该得分最高（包含machine和learning）
        assert scores[0] >= scores[1]
        assert scores[0] > scores[2]
        # 第二个文档包含learning和algorithms，应该高于第三个
        assert scores[1] > scores[2]
    
    def test_compute_scores_no_overlap(self):
        """测试无重叠关键词"""
        query = "python programming"
        documents = ["java development", "javascript coding"]
        
        scores = self.reranker.compute_scores(query, documents)
        
        # 应该都是低分（无重叠）
        assert all(score == 0.0 for score in scores)
    
    def test_rerank_empty_candidates(self):
        """测试空候选列表"""
        results = self.reranker.rerank("test", [], top_k=5)
        assert results == []
    
    def test_rerank_string_candidates(self):
        """测试字符串候选"""
        candidates = [
            "machine learning basics",
            "deep neural networks",
            "natural language processing"
        ]
        
        results = self.reranker.rerank("machine learning", candidates, top_k=2)
        
        # 应返回2个结果
        assert len(results) == 2
        # 第一个应该是最相关的
        assert results[0].index == 0
        assert results[0].score > results[1].score
    
    def test_rerank_dict_candidates(self):
        """测试字典候选"""
        candidates = [
            {"content": "python tutorial", "file_id": "file1"},
            {"content": "java guide", "file_id": "file2"},
            {"content": "python advanced", "file_id": "file3"}
        ]
        
        results = self.reranker.rerank("python programming", candidates, top_k=2)
        
        assert len(results) == 2
        # 应包含元数据
        assert results[0].metadata["file_id"] in ["file1", "file3"]
    
    def test_rerank_object_candidates(self):
        """测试对象候选"""
        class MockCandidate:
            def __init__(self, content, score):
                self.content = content
                self.score = score
        
        candidates = [
            MockCandidate("data science with python", 0.9),
            MockCandidate("web development", 0.8)
        ]
        
        results = self.reranker.rerank("python", candidates, top_k=1)
        
        assert len(results) == 1
        assert "python" in results[0].content
    
    def test_rerank_top_k_larger_than_candidates(self):
        """测试top_k大于候选数量"""
        candidates = ["doc1", "doc2"]
        results = self.reranker.rerank("query", candidates, top_k=10)
        
        # 应返回所有候选
        assert len(results) == 2


class TestCrossEncoderReranker:
    """测试CrossEncoder重排序器"""
    
    def test_initialization_parameters(self):
        """测试初始化参数"""
        reranker = CrossEncoderReranker(
            model_name="test-model",
            batch_size=64,
            max_length=256,
            device="cpu"
        )
        
        assert reranker.model_name == "test-model"
        assert reranker.batch_size == 64
        assert reranker.max_length == 256
        assert reranker.device == "cpu"
    
    def test_extract_content_from_string(self):
        """测试从字符串提取内容"""
        reranker = CrossEncoderReranker()
        
        content = reranker._extract_content("test string")
        assert content == "test string"
    
    def test_extract_content_from_dict(self):
        """测试从字典提取内容"""
        reranker = CrossEncoderReranker()
        
        content = reranker._extract_content({"content": "test content"})
        assert content == "test content"
        
        content = reranker._extract_content({"text": "test text"})
        assert content == "test text"
    
    def test_extract_content_from_object(self):
        """测试从对象提取内容"""
        reranker = CrossEncoderReranker()
        
        class MockObj:
            content = "object content"
        
        content = reranker._extract_content(MockObj())
        assert content == "object content"
    
    def test_extract_metadata_from_dict(self):
        """测试从字典提取元数据"""
        reranker = CrossEncoderReranker()
        
        metadata = reranker._extract_metadata({
            "content": "text",
            "file_id": "123",
            "title": "test"
        })
        
        assert "file_id" in metadata
        assert "title" in metadata
        assert "content" not in metadata  # 应移除content
    
    def test_rerank_empty_candidates(self):
        """测试空候选"""
        reranker = CrossEncoderReranker()
        results = reranker.rerank("query", [])
        assert results == []
    
    def test_rerank_small_candidate_count(self):
        """测试候选数量小于top_k"""
        reranker = CrossEncoderReranker()
        candidates = ["doc1", "doc2"]
        
        results = reranker.rerank("query", candidates, top_k=10)
        
        assert len(results) == 2
        # 应返回默认分数
        assert all(r.score == 1.0 for r in results)
    
    @patch('sentence_transformers.CrossEncoder')
    def test_load_model_success(self, mock_cross_encoder):
        """测试成功加载模型"""
        mock_model = MagicMock()
        mock_model.predict.return_value = [0.95]
        mock_cross_encoder.return_value = mock_model
        
        reranker = CrossEncoderReranker(model_name="test-model")
        reranker._load_model()
        
        assert reranker._is_loaded
        mock_cross_encoder.assert_called_once()
    
    @patch('sentence_transformers.CrossEncoder')
    def test_compute_scores_local(self, mock_cross_encoder):
        """测试本地计算分数"""
        mock_model = MagicMock()
        mock_model.predict.return_value = [0.9, 0.7, 0.5]
        mock_cross_encoder.return_value = mock_model
        
        reranker = CrossEncoderReranker(model_name="test-model")
        reranker._is_loaded = True
        reranker._model = mock_model
        
        scores = reranker._compute_scores_local("test query", ["doc1", "doc2", "doc3"])
        
        assert len(scores) == 3
        assert scores == [0.9, 0.7, 0.5]
    
    def test_compute_scores_api_failure(self):
        """测试API计算失败"""
        reranker = CrossEncoderReranker(use_api=True, api_url="http://invalid-url")
        reranker._is_loaded = True
        
        with pytest.raises(RerankerError):
            reranker._compute_scores_api("query", ["doc"])
    
    @patch('sentence_transformers.CrossEncoder')
    def test_rerank_with_model(self, mock_cross_encoder):
        """测试使用模型重排序"""
        mock_model = MagicMock()
        mock_model.predict.return_value = [0.95, 0.85, 0.75]
        mock_cross_encoder.return_value = mock_model
        
        reranker = CrossEncoderReranker(model_name="test-model")
        
        candidates = [
            {"content": "doc1", "id": 1},
            {"content": "doc2", "id": 2},
            {"content": "doc3", "id": 3}
        ]
        
        results = reranker.rerank("test query", candidates, top_k=2)
        
        assert len(results) == 2
        # 最高分的应该排在第一位
        assert results[0].score == 0.95
        assert results[1].score == 0.85
    
    def test_rerank_failure_fallback(self):
        """测试重排序失败时的降级"""
        reranker = CrossEncoderReranker()
        reranker._load_model = MagicMock(side_effect=Exception("Model load failed"))
        
        candidates = ["doc1", "doc2", "doc3"]
        results = reranker.rerank("query", candidates, top_k=2)
        
        # 应返回前2个，分数为默认值
        assert len(results) == 2
        assert all(r.score == 1.0 for r in results)


class TestHybridReranker:
    """测试混合重排序器"""
    
    def setup_method(self):
        """每个测试方法前的设置"""
        self.cross_encoder = SimpleReranker()  # 用SimpleReranker模拟CrossEncoder
        self.simple_reranker = SimpleReranker()
        self.hybrid = HybridReranker(
            cross_encoder=self.cross_encoder,
            simple_reranker=self.simple_reranker
        )
    
    def test_initialization(self):
        """测试初始化"""
        hybrid = HybridReranker()
        
        assert hybrid.cross_encoder is not None
        assert hybrid.simple_reranker is not None
        assert hybrid._use_simple == False
    
    def test_compute_scores_success(self):
        """测试成功计算分数"""
        query = "test query"
        documents = ["doc1", "doc2"]
        
        scores = self.hybrid.compute_scores(query, documents)
        
        assert len(scores) == 2
        assert self.hybrid._use_simple == False
    
    def test_compute_scores_fallback(self):
        """测试计算分数失败时降级"""
        # 模拟CrossEncoder失败
        mock_cross = MagicMock()
        mock_cross.compute_scores.side_effect = Exception("Failed")
        
        hybrid = HybridReranker(
            cross_encoder=mock_cross,
            simple_reranker=self.simple_reranker
        )
        
        scores = hybrid.compute_scores("query", ["doc"])
        
        # 应切换到简单重排序
        assert hybrid._use_simple == True
        assert len(scores) == 1
    
    def test_rerank_success(self):
        """测试成功重排序"""
        candidates = ["doc1", "doc2", "doc3"]
        
        results = self.hybrid.rerank("test", candidates, top_k=2)
        
        assert len(results) == 2
        assert self.hybrid._use_simple == False
    
    def test_rerank_fallback(self):
        """测试重排序失败时降级"""
        mock_cross = MagicMock()
        mock_cross.rerank.side_effect = Exception("Failed")
        
        hybrid = HybridReranker(
            cross_encoder=mock_cross,
            simple_reranker=self.simple_reranker
        )
        
        results = hybrid.rerank("query", ["doc1", "doc2"], top_k=1)
        
        # 应切换到简单重排序
        assert hybrid._use_simple == True
        assert len(results) == 1


class TestFactoryFunctions:
    """测试工厂函数"""
    
    def test_get_reranker_simple(self):
        """测试获取简单重排序器"""
        reranker = get_reranker(use_cross_encoder=False)
        
        assert isinstance(reranker, SimpleReranker)
    
    @patch('sentence_transformers.CrossEncoder')
    def test_get_reranker_cross_encoder(self, mock_cross_encoder):
        """测试获取CrossEncoder重排序器"""
        mock_model = MagicMock()
        mock_model.predict.return_value = [0.9]
        mock_cross_encoder.return_value = mock_model
        
        reranker = get_reranker(use_cross_encoder=True)
        
        assert isinstance(reranker, HybridReranker)
    
    def test_get_reranker_cross_encoder_failure(self):
        """测试CrossEncoder创建失败"""
        # 在无法创建CrossEncoder时，应返回SimpleReranker
        reranker = get_reranker(use_cross_encoder=True)
        
        # 应至少是简单重排序器（可能因为模型不可用而降级）
        assert isinstance(reranker, (SimpleReranker, HybridReranker))
    
    def test_get_default_reranker_singleton(self):
        """测试默认重排序器单例"""
        reranker1 = get_default_reranker()
        reranker2 = get_default_reranker()
        
        # 应返回同一个实例
        assert reranker1 is reranker2


class TestRerankerIntegration:
    """集成测试"""
    
    def test_full_reranking_workflow(self):
        """测试完整重排序流程"""
        # 创建测试数据 - 使用英文测试，因为SimpleReranker基于空格分词
        candidates = [
            {
                "content": "machine learning is a branch of AI",
                "file_id": "file1",
                "score": 0.85
            },
            {
                "content": "deep learning uses neural networks",
                "file_id": "file2",
                "score": 0.75
            },
            {
                "content": "natural language processing handles text",
                "file_id": "file3",
                "score": 0.65
            }
        ]
        
        query = "machine learning algorithms"
        
        # 使用简单重排序器测试
        reranker = SimpleReranker()
        results = reranker.rerank(query, candidates, top_k=2)
        
        # 验证结果
        assert len(results) == 2
        # 第一个文档应该最相关（包含"machine"和"learning"）
        assert results[0].score >= results[1].score
        # 元数据应该保留
        assert all(r.metadata is not None for r in results)
        assert all("file_id" in r.metadata for r in results)
    
    def test_reranker_with_different_query_types(self):
        """测试不同类型查询的重排序"""
        reranker = SimpleReranker()
        
        # 使用英文测试
        candidates = [
            "Python programming language",
            "Java development tools",
            "Machine learning algorithms",
            "Data science analysis"
        ]
        
        # 技术查询
        tech_results = reranker.rerank("programming language", candidates, top_k=2)
        assert len(tech_results) == 2
        
        # 学术查询
        academic_results = reranker.rerank("machine learning", candidates, top_k=2)
        assert len(academic_results) == 2
        # 应该包含相关关键词
        assert "machine learning" in academic_results[0].content.lower()
    
    def test_batch_processing(self):
        """测试批处理能力"""
        reranker = SimpleReranker()
        
        # 大量候选 - 使用英文
        candidates = [f"document content number {i}" for i in range(100)]
        
        results = reranker.rerank("document", candidates, top_k=10)
        
        # 应能处理大量数据
        assert len(results) == 10
        # 应按相关性排序（所有包含document的都会有分数）
        assert all(r.score >= 0 for r in results)


class TestRerankerEdgeCases:
    """边缘情况测试"""
    
    def test_empty_query(self):
        """测试空查询"""
        reranker = SimpleReranker()
        
        results = reranker.rerank("", ["doc1", "doc2"], top_k=2)
        
        # 应返回结果（所有分数为0）
        assert len(results) == 2
        assert all(r.score == 0.0 for r in results)
    
    def test_special_characters_in_query(self):
        """测试特殊字符查询"""
        reranker = SimpleReranker()
        
        query = "查询@#$%"
        candidates = ["正常文档", "特殊@字符"]
        
        results = reranker.rerank(query, candidates, top_k=1)
        
        assert len(results) == 1
    
    def test_very_long_query(self):
        """测试长查询"""
        reranker = SimpleReranker()
        
        query = "这是一个非常长的查询" * 10
        candidates = ["短文档", "长查询相关文档"]
        
        results = reranker.rerank(query, candidates, top_k=1)
        
        assert len(results) == 1
    
    def test_unicode_content(self):
        """测试Unicode内容"""
        reranker = SimpleReranker()
        
        candidates = ["中文文档", "English document", "混合Mixed内容"]
        
        results = reranker.rerank("中文", candidates, top_k=2)
        
        assert len(results) == 2
        # 第一个应该是中文文档
        assert "中文" in results[0].content
    
    def test_duplicate_candidates(self):
        """测试重复候选"""
        reranker = SimpleReranker()
        
        candidates = ["相同内容", "相同内容", "不同内容"]
        
        results = reranker.rerank("相同", candidates, top_k=2)
        
        assert len(results) == 2
        # 重复内容应该有相同分数
        assert results[0].score == results[1].score


if __name__ == "__main__":
    pytest.main([__file__, "-v"])