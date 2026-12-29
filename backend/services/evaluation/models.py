"""
MLOps 评估流水线数据模型

定义评估相关的数据结构，包括用户反馈、评估指标、评估记录、Bad Case和评估数据集。
"""

import json
import uuid
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional


class IssueType(str, Enum):
    """问题类型枚举"""

    ANSWER_INCORRECT = "answer_incorrect"
    MISSING_CITATION = "missing_citation"
    HALLUCINATION = "hallucination"
    IRRELEVANT = "irrelevant"
    FORMAT_ERROR = "format_error"
    OTHER = "other"


class SeverityLevel(str, Enum):
    """严重程度枚举"""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class BadCaseStatus(str, Enum):
    """Bad Case 状态枚举"""

    NEW = "new"
    TRIAGED = "triaged"
    IN_PROGRESS = "in_progress"
    RESOLVED = "resolved"
    CLOSED = "closed"


class QAFeedback:
    """用户反馈模型"""

    def __init__(
        self,
        question: str,
        answer: str,
        rating: int,
        comment: Optional[str] = None,
        sources: Optional[List[Dict[str, Any]]] = None,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        feedback_id: Optional[str] = None,
        created_at: Optional[datetime] = None,
    ):
        self.feedback_id = feedback_id or str(uuid.uuid4())
        self.question = question
        self.answer = answer
        self.rating = rating
        self.comment = comment
        self.sources = sources or []
        self.session_id = session_id
        self.user_id = user_id
        self.created_at = created_at or datetime.utcnow()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "feedback_id": self.feedback_id,
            "question": self.question,
            "answer": self.answer,
            "rating": self.rating,
            "comment": self.comment,
            "sources": self.sources,
            "session_id": self.session_id,
            "user_id": self.user_id,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "QAFeedback":
        created_at = data.get("created_at")
        if isinstance(created_at, str):
            created_at = datetime.fromisoformat(created_at)
        return cls(
            feedback_id=data.get("feedback_id"),
            question=data["question"],
            answer=data["answer"],
            rating=data["rating"],
            comment=data.get("comment"),
            sources=data.get("sources", []),
            session_id=data.get("session_id"),
            user_id=data.get("user_id"),
            created_at=created_at,
        )


class QAMetrics:
    """评估指标模型"""

    def __init__(
        self,
        citation_accuracy: float = 0.0,
        faithfulness: float = 0.0,
        answer_relevance: float = 0.0,
        completeness: float = 0.0,
        overall_score: Optional[float] = None,
    ):
        self.citation_accuracy = citation_accuracy
        self.faithfulness = faithfulness
        self.answer_relevance = answer_relevance
        self.completeness = completeness
        self.overall_score = overall_score or self._calculate_overall()

    def _calculate_overall(self) -> float:
        scores = [
            self.citation_accuracy,
            self.faithfulness,
            self.answer_relevance,
            self.completeness,
        ]
        valid_scores = [s for s in scores if s > 0]
        if not valid_scores:
            return 0.0
        return sum(valid_scores) / len(valid_scores)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "citation_accuracy": self.citation_accuracy,
            "faithfulness": self.faithfulness,
            "answer_relevance": self.answer_relevance,
            "completeness": self.completeness,
            "overall_score": self.overall_score,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "QAMetrics":
        return cls(
            citation_accuracy=data.get("citation_accuracy", 0.0),
            faithfulness=data.get("faithfulness", 0.0),
            answer_relevance=data.get("answer_relevance", 0.0),
            completeness=data.get("completeness", 0.0),
            overall_score=data.get("overall_score"),
        )


class EvaluationRecord:
    """评估记录模型"""

    def __init__(
        self,
        question: str,
        answer: str,
        metrics: QAMetrics,
        feedback_id: Optional[str] = None,
        record_id: Optional[str] = None,
        evaluator: Optional[str] = None,
        created_at: Optional[datetime] = None,
    ):
        self.record_id = record_id or str(uuid.uuid4())
        self.question = question
        self.answer = answer
        self.metrics = metrics
        self.feedback_id = feedback_id
        self.evaluator = evaluator
        self.created_at = created_at or datetime.utcnow()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "record_id": self.record_id,
            "question": self.question,
            "answer": self.answer,
            "metrics": self.metrics.to_dict() if self.metrics else None,
            "feedback_id": self.feedback_id,
            "evaluator": self.evaluator,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvaluationRecord":
        created_at = data.get("created_at")
        if isinstance(created_at, str):
            created_at = datetime.fromisoformat(created_at)
        metrics_data = data.get("metrics", {})
        metrics = QAMetrics.from_dict(metrics_data) if metrics_data else QAMetrics()
        return cls(
            record_id=data.get("record_id"),
            question=data["question"],
            answer=data["answer"],
            metrics=metrics,
            feedback_id=data.get("feedback_id"),
            evaluator=data.get("evaluator"),
            created_at=created_at,
        )


class BadCase:
    """Bad Case 模型"""

    def __init__(
        self,
        question: str,
        answer: str,
        issue_type: IssueType = IssueType.OTHER,
        severity: SeverityLevel = SeverityLevel.MEDIUM,
        status: BadCaseStatus = BadCaseStatus.NEW,
        assigned_to: Optional[str] = None,
        case_id: Optional[str] = None,
        created_at: Optional[datetime] = None,
        resolved_at: Optional[datetime] = None,
        notes: Optional[str] = None,
    ):
        self.case_id = case_id or str(uuid.uuid4())
        self.question = question
        self.answer = answer
        self.issue_type = issue_type if isinstance(issue_type, IssueType) else IssueType(issue_type)
        self.severity = severity if isinstance(severity, SeverityLevel) else SeverityLevel(severity)
        self.status = status if isinstance(status, BadCaseStatus) else BadCaseStatus(status)
        self.assigned_to = assigned_to
        self.created_at = created_at or datetime.utcnow()
        self.resolved_at = resolved_at
        self.notes = notes

    def to_dict(self) -> Dict[str, Any]:
        return {
            "case_id": self.case_id,
            "question": self.question,
            "answer": self.answer,
            "issue_type": self.issue_type.value,
            "severity": self.severity.value,
            "status": self.status.value,
            "assigned_to": self.assigned_to,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "resolved_at": self.resolved_at.isoformat() if self.resolved_at else None,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BadCase":
        created_at = data.get("created_at")
        if isinstance(created_at, str):
            created_at = datetime.fromisoformat(created_at)
        resolved_at = data.get("resolved_at")
        if isinstance(resolved_at, str):
            resolved_at = datetime.fromisoformat(resolved_at)
        return cls(
            case_id=data.get("case_id"),
            question=data["question"],
            answer=data["answer"],
            issue_type=IssueType(data.get("issue_type", IssueType.OTHER.value)),
            severity=SeverityLevel(data.get("severity", SeverityLevel.MEDIUM.value)),
            status=BadCaseStatus(data.get("status", BadCaseStatus.NEW.value)),
            assigned_to=data.get("assigned_to"),
            created_at=created_at,
            resolved_at=resolved_at,
            notes=data.get("notes"),
        )


class EvaluationDataset:
    """评估数据集模型"""

    def __init__(
        self,
        name: str,
        description: Optional[str] = None,
        questions: Optional[List[Dict[str, Any]]] = None,
        dataset_id: Optional[str] = None,
        created_at: Optional[datetime] = None,
    ):
        self.dataset_id = dataset_id or str(uuid.uuid4())
        self.name = name
        self.description = description
        self.questions = questions or []
        self.created_at = created_at or datetime.utcnow()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "name": self.name,
            "description": self.description,
            "questions": self.questions,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvaluationDataset":
        created_at = data.get("created_at")
        if isinstance(created_at, str):
            created_at = datetime.fromisoformat(created_at)
        return cls(
            dataset_id=data.get("dataset_id"),
            name=data["name"],
            description=data.get("description"),
            questions=data.get("questions", []),
            created_at=created_at,
        )

    def add_question(self, question: str, reference_answer: Optional[str] = None, metadata: Optional[Dict[str, Any]] = None) -> None:
        self.questions.append({
            "question": question,
            "reference_answer": reference_answer,
            "metadata": metadata or {},
        })
