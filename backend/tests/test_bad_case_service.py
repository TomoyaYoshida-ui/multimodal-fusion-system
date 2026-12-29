"""
Bad Case 服务单元测试

测试 BadCaseService 的自动检测、创建、查询、更新和统计功能。
"""

import os
import sys

_backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _backend_dir not in sys.path:
    sys.path.insert(0, _backend_dir)

from services.evaluation.models import (
    BadCase,
    BadCaseStatus,
    IssueType,
    SeverityLevel,
    QAMetrics,
)
from services.evaluation.bad_case_service import BadCaseService


class TestBadCaseService:
    """Bad Case 服务测试类"""

    def setup_method(self):
        """每个测试方法前的初始化"""
        self.service = BadCaseService()

    def test_detect_bad_case_low_rating(self):
        """测试低评分自动检测 Bad Case"""
        qa_result = {
            "question": "什么是机器学习？",
            "answer": "机器学习是人工智能的一个分支。",
            "sources": [],
        }
        bad_case = self.service.detect_bad_case(qa_result, user_rating=1)
        assert bad_case is not None
        assert bad_case.issue_type == IssueType.ANSWER_INCORRECT
        assert bad_case.severity == SeverityLevel.CRITICAL
        assert bad_case.status == BadCaseStatus.NEW

    def test_detect_bad_case_rating_2(self):
        """测试评分为2分的 Bad Case 检测"""
        qa_result = {
            "question": "什么是机器学习？",
            "answer": "机器学习是人工智能的一个分支。",
            "sources": [],
        }
        bad_case = self.service.detect_bad_case(qa_result, user_rating=2)
        assert bad_case is not None
        assert bad_case.issue_type == IssueType.ANSWER_INCORRECT
        assert bad_case.severity == SeverityLevel.HIGH

    def test_detect_bad_case_normal_rating(self):
        """测试正常评分不检测为 Bad Case"""
        qa_result = {
            "question": "什么是机器学习？",
            "answer": "机器学习是人工智能的一个分支。",
            "sources": [],
        }
        bad_case = self.service.detect_bad_case(qa_result, user_rating=4)
        assert bad_case is None

    def test_detect_bad_case_low_citation_accuracy(self):
        """测试低引用准确率自动检测 Bad Case"""
        qa_result = {
            "question": "什么是机器学习？",
            "answer": "机器学习是人工智能的一个分支（文档3）。",
            "sources": [{"id": "1", "content": "test"}],
        }
        metrics = QAMetrics(citation_accuracy=0.3, faithfulness=0.8, answer_relevance=0.7)
        bad_case = self.service.detect_bad_case(qa_result, metrics=metrics)
        assert bad_case is not None
        assert bad_case.issue_type == IssueType.MISSING_CITATION
        assert bad_case.severity == SeverityLevel.HIGH

    def test_detect_bad_case_low_faithfulness(self):
        """测试低忠实度自动检测 Bad Case"""
        qa_result = {
            "question": "什么是机器学习？",
            "answer": "机器学习是人工智能的一个分支。",
            "sources": [],
        }
        metrics = QAMetrics(citation_accuracy=0.8, faithfulness=0.4, answer_relevance=0.7)
        bad_case = self.service.detect_bad_case(qa_result, metrics=metrics)
        assert bad_case is not None
        assert bad_case.issue_type == IssueType.HALLUCINATION
        assert bad_case.severity == SeverityLevel.HIGH

    def test_detect_bad_case_low_relevance(self):
        """测试低答案相关性自动检测 Bad Case"""
        qa_result = {
            "question": "什么是机器学习？",
            "answer": "今天天气很好。",
            "sources": [],
        }
        metrics = QAMetrics(citation_accuracy=0.8, faithfulness=0.8, answer_relevance=0.3)
        bad_case = self.service.detect_bad_case(qa_result, metrics=metrics)
        assert bad_case is not None
        assert bad_case.issue_type == IssueType.IRRELEVANT

    def test_detect_bad_case_hallucination_keywords(self):
        """测试幻觉关键词检测"""
        qa_result = {
            "question": "这个答案对吗？",
            "answer": "这个答案是编造的，完全不存在。",
            "sources": [],
        }
        bad_case = self.service.detect_bad_case(qa_result)
        assert bad_case is not None
        assert bad_case.issue_type == IssueType.HALLUCINATION
        assert bad_case.severity == SeverityLevel.HIGH

    def test_detect_bad_case_format_error_empty(self):
        """测试空答案格式错误检测"""
        qa_result = {
            "question": "什么是机器学习？",
            "answer": "",
            "sources": [],
        }
        bad_case = self.service.detect_bad_case(qa_result)
        assert bad_case is not None
        assert IssueType.FORMAT_ERROR in [
            bad_case.issue_type,
        ] or "格式错误" in (bad_case.notes or "")

    def test_detect_bad_case_format_error_too_short(self):
        """测试过短答案格式错误检测"""
        qa_result = {
            "question": "什么是机器学习？",
            "answer": "不知道",
            "sources": [],
        }
        bad_case = self.service.detect_bad_case(qa_result)
        assert bad_case is not None

    def test_detect_bad_case_normal_case(self):
        """测试正常情况不检测为 Bad Case"""
        qa_result = {
            "question": "什么是机器学习？",
            "answer": "机器学习是人工智能的一个重要分支，它使计算机能够从数据中学习。",
            "sources": [{"id": "1", "content": "机器学习是人工智能的分支"}],
        }
        metrics = QAMetrics(citation_accuracy=0.9, faithfulness=0.9, answer_relevance=0.9)
        bad_case = self.service.detect_bad_case(qa_result, metrics=metrics, user_rating=5)
        assert bad_case is None

    def test_detect_bad_case_multiple_issues(self):
        """测试多个问题同时存在的情况"""
        qa_result = {
            "question": "什么是机器学习？",
            "answer": "编造的答案（文档99）。",
            "sources": [],
        }
        metrics = QAMetrics(citation_accuracy=0.0, faithfulness=0.2, answer_relevance=0.1)
        bad_case = self.service.detect_bad_case(qa_result, metrics=metrics, user_rating=1)
        assert bad_case is not None
        assert bad_case.severity == SeverityLevel.CRITICAL

    def test_create_bad_case(self):
        """测试创建 Bad Case 记录"""
        data = {
            "question": "测试问题",
            "answer": "测试答案",
            "issue_type": "answer_incorrect",
            "severity": "high",
            "status": "new",
        }
        bad_case = self.service.create_bad_case(data)
        assert bad_case is not None
        assert bad_case.case_id is not None
        assert bad_case.question == "测试问题"
        assert bad_case.answer == "测试答案"
        assert bad_case.issue_type == IssueType.ANSWER_INCORRECT
        assert bad_case.severity == SeverityLevel.HIGH
        assert bad_case.status == BadCaseStatus.NEW

    def test_get_bad_cases_pagination(self):
        """测试分页查询 Bad Case"""
        for i in range(25):
            self.service.create_bad_case({
                "question": f"问题{i}",
                "answer": f"答案{i}",
                "issue_type": "answer_incorrect",
                "severity": "medium",
                "status": "new",
            })

        cases, total = self.service.get_bad_cases(page=1, page_size=10)
        assert total == 25
        assert len(cases) == 10

        cases, total = self.service.get_bad_cases(page=3, page_size=10)
        assert len(cases) == 5

    def test_get_bad_cases_filter_by_status(self):
        """测试按状态过滤 Bad Case"""
        self.service.create_bad_case({
            "question": "问题1",
            "answer": "答案1",
            "issue_type": "answer_incorrect",
            "severity": "medium",
            "status": "new",
        })
        self.service.create_bad_case({
            "question": "问题2",
            "answer": "答案2",
            "issue_type": "answer_incorrect",
            "severity": "medium",
            "status": "resolved",
        })

        cases, total = self.service.get_bad_cases(status=BadCaseStatus.NEW)
        assert total == 1
        assert cases[0].question == "问题1"

    def test_get_bad_cases_filter_by_severity(self):
        """测试按严重程度过滤 Bad Case"""
        self.service.create_bad_case({
            "question": "问题1",
            "answer": "答案1",
            "issue_type": "answer_incorrect",
            "severity": "high",
            "status": "new",
        })
        self.service.create_bad_case({
            "question": "问题2",
            "answer": "答案2",
            "issue_type": "answer_incorrect",
            "severity": "low",
            "status": "new",
        })

        cases, total = self.service.get_bad_cases(severity=SeverityLevel.HIGH)
        assert total == 1
        assert cases[0].question == "问题1"

    def test_update_bad_case_status(self):
        """测试更新 Bad Case 状态"""
        bad_case = self.service.create_bad_case({
            "question": "测试问题",
            "answer": "测试答案",
            "issue_type": "answer_incorrect",
            "severity": "medium",
            "status": "new",
        })

        updated = self.service.update_bad_case_status(
            bad_case.case_id, BadCaseStatus.IN_PROGRESS, assigned_to="user1"
        )
        assert updated is not None
        assert updated.status == BadCaseStatus.IN_PROGRESS
        assert updated.assigned_to == "user1"

    def test_update_bad_case_status_resolved(self):
        """测试更新为已解决状态时设置 resolved_at"""
        bad_case = self.service.create_bad_case({
            "question": "测试问题",
            "answer": "测试答案",
            "issue_type": "answer_incorrect",
            "severity": "medium",
            "status": "new",
        })

        assert bad_case.resolved_at is None

        updated = self.service.update_bad_case_status(
            bad_case.case_id, BadCaseStatus.RESOLVED
        )
        assert updated is not None
        assert updated.status == BadCaseStatus.RESOLVED
        assert updated.resolved_at is not None

    def test_update_bad_case_status_not_found(self):
        """测试更新不存在的 Bad Case"""
        result = self.service.update_bad_case_status(
            "nonexistent_id", BadCaseStatus.RESOLVED
        )
        assert result is None

    def test_get_bad_case_stats(self):
        """测试获取 Bad Case 统计信息"""
        self.service.create_bad_case({
            "question": "问题1",
            "answer": "答案1",
            "issue_type": "answer_incorrect",
            "severity": "high",
            "status": "new",
        })
        self.service.create_bad_case({
            "question": "问题2",
            "answer": "答案2",
            "issue_type": "hallucination",
            "severity": "critical",
            "status": "in_progress",
        })
        self.service.create_bad_case({
            "question": "问题3",
            "answer": "答案3",
            "issue_type": "irrelevant",
            "severity": "low",
            "status": "resolved",
        })

        stats = self.service.get_bad_case_stats()
        assert stats["total"] == 3
        assert stats["new_count"] == 1
        assert stats["in_progress_count"] == 1
        assert stats["resolved_count"] == 1
        assert stats["status_distribution"]["new"] == 1
        assert stats["status_distribution"]["in_progress"] == 1
        assert stats["status_distribution"]["resolved"] == 1
        assert stats["severity_distribution"]["high"] == 1
        assert stats["severity_distribution"]["critical"] == 1
        assert stats["severity_distribution"]["low"] == 1
        assert stats["issue_type_distribution"]["answer_incorrect"] == 1
        assert stats["issue_type_distribution"]["hallucination"] == 1
        assert stats["issue_type_distribution"]["irrelevant"] == 1

    def test_get_bad_case_by_id(self):
        """测试根据 ID 获取 Bad Case"""
        bad_case = self.service.create_bad_case({
            "question": "测试问题",
            "answer": "测试答案",
            "issue_type": "answer_incorrect",
            "severity": "medium",
            "status": "new",
        })

        found = self.service.get_bad_case_by_id(bad_case.case_id)
        assert found is not None
        assert found.question == "测试问题"

        not_found = self.service.get_bad_case_by_id("nonexistent_id")
        assert not_found is None

    def test_bad_case_to_dict_and_from_dict(self):
        """测试 Bad Case 字典序列化和反序列化"""
        bad_case = BadCase(
            question="测试问题",
            answer="测试答案",
            issue_type=IssueType.ANSWER_INCORRECT,
            severity=SeverityLevel.HIGH,
            status=BadCaseStatus.NEW,
            notes="测试备注",
        )

        data = bad_case.to_dict()
        assert data["question"] == "测试问题"
        assert data["issue_type"] == "answer_incorrect"
        assert data["severity"] == "high"
        assert data["status"] == "new"

        restored = BadCase.from_dict(data)
        assert restored.question == "测试问题"
        assert restored.issue_type == IssueType.ANSWER_INCORRECT
        assert restored.severity == SeverityLevel.HIGH
        assert restored.status == BadCaseStatus.NEW

    def test_qa_metrics_calculation(self):
        """测试 QAMetrics 计算"""
        metrics = QAMetrics(
            citation_accuracy=0.8,
            faithfulness=0.7,
            answer_relevance=0.9,
        )
        assert metrics.citation_accuracy == 0.8
        assert metrics.faithfulness == 0.7
        assert metrics.answer_relevance == 0.9
        assert metrics.overall_score is not None
        assert 0 < metrics.overall_score <= 1.0

    def test_issue_type_enum(self):
        """测试问题类型枚举"""
        assert IssueType.ANSWER_INCORRECT.value == "answer_incorrect"
        assert IssueType.MISSING_CITATION.value == "missing_citation"
        assert IssueType.HALLUCINATION.value == "hallucination"
        assert IssueType.IRRELEVANT.value == "irrelevant"
        assert IssueType.FORMAT_ERROR.value == "format_error"
        assert IssueType.OTHER.value == "other"

    def test_severity_level_enum(self):
        """测试严重程度枚举"""
        assert SeverityLevel.LOW.value == "low"
        assert SeverityLevel.MEDIUM.value == "medium"
        assert SeverityLevel.HIGH.value == "high"
        assert SeverityLevel.CRITICAL.value == "critical"

    def test_bad_case_status_enum(self):
        """测试 Bad Case 状态枚举"""
        assert BadCaseStatus.NEW.value == "new"
        assert BadCaseStatus.TRIAGED.value == "triaged"
        assert BadCaseStatus.IN_PROGRESS.value == "in_progress"
        assert BadCaseStatus.RESOLVED.value == "resolved"
        assert BadCaseStatus.CLOSED.value == "closed"

    def test_get_bad_case_singleton(self):
        """测试单例模式获取 Bad Case 服务"""
        from services.evaluation.bad_case_service import get_bad_case_service
        service1 = get_bad_case_service()
        service2 = get_bad_case_service()
        assert service1 is service2
