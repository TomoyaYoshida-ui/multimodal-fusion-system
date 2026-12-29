"""
用户反馈服务单元测试
测试反馈提交、查询、统计和解决功能
"""

import pytest
import asyncio
from unittest.mock import patch, MagicMock

from services.evaluation.feedback_service import FeedbackService


@pytest.fixture
def feedback_service():
    """创建反馈服务实例"""
    service = FeedbackService()
    service._memory_store = {}
    return service


@pytest.fixture
def sample_feedback_data():
    """示例反馈数据"""
    return {
        "question": "什么是RAG？",
        "answer": "RAG是检索增强生成的缩写",
        "rating": 5,
        "comment": "回答很准确",
        "session_id": "test-session-123",
        "sources": [
            {"file_id": "file1", "score": 0.95},
            {"file_id": "file2", "score": 0.85},
        ],
        "user_id": "user123",
    }


class TestFeedbackServiceSubmit:
    """测试反馈提交功能"""

    @pytest.mark.asyncio
    async def test_submit_feedback_success(self, feedback_service, sample_feedback_data):
        """测试成功提交反馈"""
        with patch.object(feedback_service, '_use_db', False):
            result = await feedback_service.submit_feedback(sample_feedback_data)

            assert result["id"] is not None
            assert result["question"] == sample_feedback_data["question"]
            assert result["answer"] == sample_feedback_data["answer"]
            assert result["rating"] == sample_feedback_data["rating"]
            assert result["comment"] == sample_feedback_data["comment"]
            assert result["session_id"] == sample_feedback_data["session_id"]
            assert len(result["sources"]) == 2
            assert result["user_id"] == sample_feedback_data["user_id"]
            assert result["is_resolved"] is False
            assert result["resolved_at"] is None
            assert result["created_at"] is not None

    @pytest.mark.asyncio
    async def test_submit_feedback_rating_1(self, feedback_service):
        """测试最低评分1"""
        data = {
            "question": "测试问题",
            "answer": "测试回答",
            "rating": 1,
        }
        with patch.object(feedback_service, '_use_db', False):
            result = await feedback_service.submit_feedback(data)
            assert result["rating"] == 1

    @pytest.mark.asyncio
    async def test_submit_feedback_rating_5(self, feedback_service):
        """测试最高评分5"""
        data = {
            "question": "测试问题",
            "answer": "测试回答",
            "rating": 5,
        }
        with patch.object(feedback_service, '_use_db', False):
            result = await feedback_service.submit_feedback(data)
            assert result["rating"] == 5

    @pytest.mark.asyncio
    async def test_submit_feedback_invalid_rating_0(self, feedback_service):
        """测试无效评分0"""
        data = {
            "question": "测试问题",
            "answer": "测试回答",
            "rating": 0,
        }
        with patch.object(feedback_service, '_use_db', False):
            with pytest.raises(ValueError, match="Rating must be an integer between 1 and 5"):
                await feedback_service.submit_feedback(data)

    @pytest.mark.asyncio
    async def test_submit_feedback_invalid_rating_6(self, feedback_service):
        """测试无效评分6"""
        data = {
            "question": "测试问题",
            "answer": "测试回答",
            "rating": 6,
        }
        with patch.object(feedback_service, '_use_db', False):
            with pytest.raises(ValueError, match="Rating must be an integer between 1 and 5"):
                await feedback_service.submit_feedback(data)

    @pytest.mark.asyncio
    async def test_submit_feedback_invalid_rating_none(self, feedback_service):
        """测试评分为None"""
        data = {
            "question": "测试问题",
            "answer": "测试回答",
            "rating": None,
        }
        with patch.object(feedback_service, '_use_db', False):
            with pytest.raises(ValueError, match="Rating must be an integer between 1 and 5"):
                await feedback_service.submit_feedback(data)

    @pytest.mark.asyncio
    async def test_submit_feedback_invalid_rating_string(self, feedback_service):
        """测试评分类型错误"""
        data = {
            "question": "测试问题",
            "answer": "测试回答",
            "rating": "5",
        }
        with patch.object(feedback_service, '_use_db', False):
            with pytest.raises(ValueError, match="Rating must be an integer between 1 and 5"):
                await feedback_service.submit_feedback(data)

    @pytest.mark.asyncio
    async def test_submit_feedback_no_comment(self, feedback_service):
        """测试无评论提交"""
        data = {
            "question": "测试问题",
            "answer": "测试回答",
            "rating": 4,
        }
        with patch.object(feedback_service, '_use_db', False):
            result = await feedback_service.submit_feedback(data)
            assert result["comment"] is None

    @pytest.mark.asyncio
    async def test_submit_feedback_no_sources(self, feedback_service):
        """测试无来源提交"""
        data = {
            "question": "测试问题",
            "answer": "测试回答",
            "rating": 4,
        }
        with patch.object(feedback_service, '_use_db', False):
            result = await feedback_service.submit_feedback(data)
            assert result["sources"] == []

    @pytest.mark.asyncio
    async def test_submit_feedback_unique_id(self, feedback_service):
        """测试每次提交生成唯一ID"""
        data = {
            "question": "测试问题",
            "answer": "测试回答",
            "rating": 4,
        }
        with patch.object(feedback_service, '_use_db', False):
            result1 = await feedback_service.submit_feedback(data)
            result2 = await feedback_service.submit_feedback(data)
            assert result1["id"] != result2["id"]


class TestFeedbackServiceGetBySession:
    """测试按会话获取反馈"""

    @pytest.mark.asyncio
    async def test_get_feedback_by_session(self, feedback_service, sample_feedback_data):
        """测试获取指定会话的反馈"""
        with patch.object(feedback_service, '_use_db', False):
            await feedback_service.submit_feedback(sample_feedback_data)
            await feedback_service.submit_feedback({
                **sample_feedback_data,
                "rating": 3,
                "comment": "第二个反馈",
            })

            result = await feedback_service.get_feedback_by_session("test-session-123")
            assert len(result) == 2

    @pytest.mark.asyncio
    async def test_get_feedback_by_session_empty(self, feedback_service):
        """测试获取不存在会话的反馈"""
        with patch.object(feedback_service, '_use_db', False):
            result = await feedback_service.get_feedback_by_session("nonexistent-session")
            assert len(result) == 0

    @pytest.mark.asyncio
    async def test_get_feedback_by_session_order(self, feedback_service, sample_feedback_data):
        """测试反馈按时间倒序排列"""
        with patch.object(feedback_service, '_use_db', False):
            result1 = await feedback_service.submit_feedback({
                **sample_feedback_data,
                "rating": 1,
            })
            result2 = await feedback_service.submit_feedback({
                **sample_feedback_data,
                "rating": 5,
            })

            feedback_list = await feedback_service.get_feedback_by_session("test-session-123")
            assert len(feedback_list) == 2
            assert feedback_list[0]["rating"] == 5
            assert feedback_list[1]["rating"] == 1

    @pytest.mark.asyncio
    async def test_get_feedback_different_sessions(self, feedback_service):
        """测试不同会话的反馈互不干扰"""
        with patch.object(feedback_service, '_use_db', False):
            await feedback_service.submit_feedback({
                "question": "问题1",
                "answer": "回答1",
                "rating": 5,
                "session_id": "session-1",
            })
            await feedback_service.submit_feedback({
                "question": "问题2",
                "answer": "回答2",
                "rating": 3,
                "session_id": "session-2",
            })

            result1 = await feedback_service.get_feedback_by_session("session-1")
            result2 = await feedback_service.get_feedback_by_session("session-2")

            assert len(result1) == 1
            assert result1[0]["question"] == "问题1"
            assert len(result2) == 1
            assert result2[0]["question"] == "问题2"


class TestFeedbackServiceStats:
    """测试反馈统计功能"""

    @pytest.mark.asyncio
    async def test_get_stats_empty(self, feedback_service):
        """测试空数据统计"""
        with patch.object(feedback_service, '_use_db', False):
            stats = await feedback_service.get_feedback_stats()
            assert stats["total_feedback"] == 0
            assert stats["average_rating"] == 0.0
            assert stats["resolved_count"] == 0
            assert stats["resolved_rate"] == 0.0
            for r in range(1, 6):
                assert stats["rating_distribution"][str(r)] == 0

    @pytest.mark.asyncio
    async def test_get_stats_single_feedback(self, feedback_service, sample_feedback_data):
        """测试单条反馈统计"""
        with patch.object(feedback_service, '_use_db', False):
            await feedback_service.submit_feedback(sample_feedback_data)
            stats = await feedback_service.get_feedback_stats()

            assert stats["total_feedback"] == 1
            assert stats["average_rating"] == 5.0
            assert stats["rating_distribution"]["5"] == 1
            assert stats["rating_distribution"]["1"] == 0
            assert stats["resolved_count"] == 0
            assert stats["resolved_rate"] == 0.0

    @pytest.mark.asyncio
    async def test_get_stats_multiple_ratings(self, feedback_service):
        """测试多种评分的统计"""
        with patch.object(feedback_service, '_use_db', False):
            for rating in [1, 2, 3, 4, 5]:
                await feedback_service.submit_feedback({
                    "question": f"问题{rating}",
                    "answer": f"回答{rating}",
                    "rating": rating,
                })

            stats = await feedback_service.get_feedback_stats()

            assert stats["total_feedback"] == 5
            assert stats["average_rating"] == 3.0
            for r in range(1, 6):
                assert stats["rating_distribution"][str(r)] == 1

    @pytest.mark.asyncio
    async def test_get_stats_with_resolved(self, feedback_service, sample_feedback_data):
        """测试含已解决反馈的统计"""
        with patch.object(feedback_service, '_use_db', False):
            result1 = await feedback_service.submit_feedback(sample_feedback_data)
            await feedback_service.submit_feedback({
                **sample_feedback_data,
                "rating": 2,
                "session_id": "session-2",
            })

            await feedback_service.resolve_feedback(result1["id"])
            stats = await feedback_service.get_feedback_stats()

            assert stats["total_feedback"] == 2
            assert stats["resolved_count"] == 1
            assert stats["resolved_rate"] == 0.5


class TestFeedbackServiceResolve:
    """测试反馈解决功能"""

    @pytest.mark.asyncio
    async def test_resolve_feedback_success(self, feedback_service, sample_feedback_data):
        """测试成功标记反馈已解决"""
        with patch.object(feedback_service, '_use_db', False):
            submit_result = await feedback_service.submit_feedback(sample_feedback_data)
            assert submit_result["is_resolved"] is False

            resolved = await feedback_service.resolve_feedback(submit_result["id"])

            assert resolved is not None
            assert resolved["id"] == submit_result["id"]
            assert resolved["is_resolved"] is True
            assert resolved["resolved_at"] is not None

    @pytest.mark.asyncio
    async def test_resolve_feedback_not_found(self, feedback_service):
        """测试解决不存在的反馈"""
        with patch.object(feedback_service, '_use_db', False):
            result = await feedback_service.resolve_feedback("nonexistent-id")
            assert result is None

    @pytest.mark.asyncio
    async def test_resolve_feedback_twice(self, feedback_service, sample_feedback_data):
        """测试重复解决反馈"""
        with patch.object(feedback_service, '_use_db', False):
            submit_result = await feedback_service.submit_feedback(sample_feedback_data)

            resolved1 = await feedback_service.resolve_feedback(submit_result["id"])
            resolved2 = await feedback_service.resolve_feedback(submit_result["id"])

            assert resolved1 is not None
            assert resolved2 is not None
            assert resolved1["is_resolved"] is True
            assert resolved2["is_resolved"] is True

    @pytest.mark.asyncio
    async def test_resolve_updates_updated_at(self, feedback_service, sample_feedback_data):
        """测试解决操作更新updated_at"""
        with patch.object(feedback_service, '_use_db', False):
            submit_result = await feedback_service.submit_feedback(sample_feedback_data)
            original_updated = submit_result["updated_at"]

            import asyncio
            await asyncio.sleep(0.01)

            resolved = await feedback_service.resolve_feedback(submit_result["id"])

            assert resolved["updated_at"] is not None
            assert resolved["updated_at"] != original_updated


class TestFeedbackServiceIntegration:
    """集成测试：完整流程测试"""

    @pytest.mark.asyncio
    async def test_full_workflow(self, feedback_service):
        """测试完整工作流：提交->查询->统计->解决"""
        with patch.object(feedback_service, '_use_db', False):
            session_id = "integration-test-session"

            data1 = {
                "question": "问题1",
                "answer": "回答1",
                "rating": 5,
                "comment": "很好",
                "session_id": session_id,
                "sources": [{"file_id": "f1"}],
            }
            data2 = {
                "question": "问题2",
                "answer": "回答2",
                "rating": 2,
                "comment": "需要改进",
                "session_id": session_id,
            }
            data3 = {
                "question": "问题3",
                "answer": "回答3",
                "rating": 4,
                "session_id": "other-session",
            }

            fb1 = await feedback_service.submit_feedback(data1)
            fb2 = await feedback_service.submit_feedback(data2)
            fb3 = await feedback_service.submit_feedback(data3)

            session_feedback = await feedback_service.get_feedback_by_session(session_id)
            assert len(session_feedback) == 2

            stats = await feedback_service.get_feedback_stats()
            assert stats["total_feedback"] == 3
            assert stats["rating_distribution"]["5"] == 1
            assert stats["rating_distribution"]["4"] == 1
            assert stats["rating_distribution"]["2"] == 1

            resolved = await feedback_service.resolve_feedback(fb2["id"])
            assert resolved["is_resolved"] is True

            stats_after = await feedback_service.get_feedback_stats()
            assert stats_after["resolved_count"] == 1
            assert stats_after["resolved_rate"] == pytest.approx(1/3, rel=1e-4)

    @pytest.mark.asyncio
    async def test_sources_preserved(self, feedback_service):
        """测试来源数据正确保存和读取"""
        with patch.object(feedback_service, '_use_db', False):
            sources = [
                {"file_id": "file-1", "score": 0.95, "filename": "test.pdf"},
                {"file_id": "file-2", "score": 0.88, "filename": "test2.pdf"},
            ]
            data = {
                "question": "测试问题",
                "answer": "测试回答",
                "rating": 4,
                "sources": sources,
            }

            result = await feedback_service.submit_feedback(data)
            assert len(result["sources"]) == 2
            assert result["sources"][0]["file_id"] == "file-1"
            assert result["sources"][0]["score"] == 0.95
            assert result["sources"][1]["file_id"] == "file-2"
