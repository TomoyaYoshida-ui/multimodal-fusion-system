"""
MLOps 评估流水线数据模型使用示例

演示如何使用评估数据模型进行用户反馈收集、评估指标计算、Bad Case管理等操作。
"""

import json
from datetime import datetime

from backend.services.evaluation import (
    QAFeedback,
    QAMetrics,
    EvaluationRecord,
    BadCase,
    EvaluationDataset,
    IssueType,
    SeverityLevel,
    BadCaseStatus,
)


def example_qa_feedback():
    """示例1: 用户反馈模型使用"""
    print("=" * 60)
    print("示例1: 用户反馈模型 (QAFeedback)")
    print("=" * 60)

    feedback = QAFeedback(
        question="什么是RAG？它的工作原理是什么？",
        answer="RAG（检索增强生成）是一种结合了信息检索和文本生成的技术...",
        rating=4,
        comment="回答很清晰，但希望能有更多实际应用案例",
        sources=[
            {"file_id": "file-001", "filename": "rag_intro.pdf", "chunk_index": 5},
            {"file_id": "file-002", "filename": "llm_survey.pdf", "chunk_index": 12},
        ],
        session_id="sess-abc123",
        user_id="user-xyz789",
    )

    print(f"反馈ID: {feedback.feedback_id}")
    print(f"问题: {feedback.question}")
    print(f"评分: {feedback.rating}/5")
    print(f"评论: {feedback.comment}")
    print(f"用户ID: {feedback.user_id}")
    print(f"创建时间: {feedback.created_at}")

    feedback_dict = feedback.to_dict()
    print(f"\n转换为字典:")
    print(json.dumps(feedback_dict, ensure_ascii=False, indent=2))

    feedback_from_dict = QAFeedback.from_dict(feedback_dict)
    print(f"\n从字典恢复后，反馈ID一致: {feedback.feedback_id == feedback_from_dict.feedback_id}")

    return feedback


def example_qa_metrics():
    """示例2: 评估指标模型使用"""
    print("\n" + "=" * 60)
    print("示例2: 评估指标模型 (QAMetrics)")
    print("=" * 60)

    metrics = QAMetrics(
        citation_accuracy=0.92,
        faithfulness=0.88,
        answer_relevance=0.95,
        completeness=0.85,
    )

    print(f"引用准确率: {metrics.citation_accuracy}")
    print(f"忠实度: {metrics.faithfulness}")
    print(f"回答相关性: {metrics.answer_relevance}")
    print(f"完整性: {metrics.completeness}")
    print(f"综合评分: {metrics.overall_score:.4f}")

    metrics_dict = metrics.to_dict()
    print(f"\n转换为字典:")
    print(json.dumps(metrics_dict, ensure_ascii=False, indent=2))

    metrics_from_dict = QAMetrics.from_dict(metrics_dict)
    print(f"\n从字典恢复后，综合评分一致: {abs(metrics.overall_score - metrics_from_dict.overall_score) < 0.0001}")

    return metrics


def example_evaluation_record():
    """示例3: 评估记录模型使用"""
    print("\n" + "=" * 60)
    print("示例3: 评估记录模型 (EvaluationRecord)")
    print("=" * 60)

    metrics = QAMetrics(
        citation_accuracy=0.92,
        faithfulness=0.88,
        answer_relevance=0.95,
        completeness=0.85,
    )

    record = EvaluationRecord(
        question="什么是RAG？它的工作原理是什么？",
        answer="RAG（检索增强生成）是一种结合了信息检索和文本生成的技术...",
        metrics=metrics,
        feedback_id="fb-12345",
        evaluator="auto",
    )

    print(f"记录ID: {record.record_id}")
    print(f"问题: {record.question}")
    print(f"评估者: {record.evaluator}")
    print(f"综合评分: {record.metrics.overall_score:.4f}")
    print(f"关联反馈ID: {record.feedback_id}")
    print(f"创建时间: {record.created_at}")

    record_dict = record.to_dict()
    print(f"\n转换为字典 (metrics部分):")
    print(json.dumps(record_dict["metrics"], ensure_ascii=False, indent=2))

    record_from_dict = EvaluationRecord.from_dict(record_dict)
    print(f"\n从字典恢复后，记录ID一致: {record.record_id == record_from_dict.record_id}")

    return record


def example_bad_case():
    """示例4: Bad Case模型使用"""
    print("\n" + "=" * 60)
    print("示例4: Bad Case模型 (BadCase)")
    print("=" * 60)

    bad_case = BadCase(
        question="深度学习和机器学习有什么区别？",
        answer="深度学习是机器学习的一个分支，主要使用神经网络...",
        issue_type=IssueType.HALLUCINATION,
        severity=SeverityLevel.HIGH,
        status=BadCaseStatus.NEW,
        assigned_to="ai-engineer-01",
        notes="回答中编造了不存在的论文引用",
    )

    print(f"Case ID: {bad_case.case_id}")
    print(f"问题类型: {bad_case.issue_type.value}")
    print(f"严重程度: {bad_case.severity.value}")
    print(f"状态: {bad_case.status.value}")
    print(f"负责人: {bad_case.assigned_to}")
    print(f"备注: {bad_case.notes}")

    bad_case.status = BadCaseStatus.IN_PROGRESS
    print(f"\n状态更新为: {bad_case.status.value}")

    bad_case.status = BadCaseStatus.RESOLVED
    bad_case.resolved_at = datetime.utcnow()
    print(f"状态更新为: {bad_case.status.value}")
    print(f"解决时间: {bad_case.resolved_at}")

    bad_case_dict = bad_case.to_dict()
    print(f"\n转换为字典:")
    print(json.dumps(bad_case_dict, ensure_ascii=False, indent=2))

    bad_case_from_dict = BadCase.from_dict(bad_case_dict)
    print(f"\n从字典恢复后，Case ID一致: {bad_case.case_id == bad_case_from_dict.case_id}")
    print(f"问题类型一致: {bad_case.issue_type == bad_case_from_dict.issue_type}")

    return bad_case


def example_evaluation_dataset():
    """示例5: 评估数据集模型使用"""
    print("\n" + "=" * 60)
    print("示例5: 评估数据集模型 (EvaluationDataset)")
    print("=" * 60)

    dataset = EvaluationDataset(
        name="RAG基础知识评测集",
        description="用于评估RAG系统基础知识问答能力的标准数据集",
    )

    dataset.add_question(
        question="什么是RAG？",
        reference_answer="RAG是检索增强生成（Retrieval-Augmented Generation）的缩写...",
        metadata={"category": "基础概念", "difficulty": "easy"},
    )

    dataset.add_question(
        question="RAG和微调（Fine-tuning）有什么区别？",
        reference_answer="RAG通过检索外部知识来增强生成，而微调是通过训练数据更新模型参数...",
        metadata={"category": "对比分析", "difficulty": "medium"},
    )

    dataset.add_question(
        question="如何评估RAG系统的性能？",
        reference_answer="评估RAG系统可以从多个维度进行，包括引用准确率、忠实度、相关性、完整性等...",
        metadata={"category": "评估方法", "difficulty": "hard"},
    )

    print(f"数据集ID: {dataset.dataset_id}")
    print(f"数据集名称: {dataset.name}")
    print(f"描述: {dataset.description}")
    print(f"问题数量: {len(dataset.questions)}")

    print(f"\n问题列表:")
    for i, q in enumerate(dataset.questions, 1):
        print(f"  {i}. {q['question']}")
        print(f"     难度: {q['metadata']['difficulty']}")
        print(f"     分类: {q['metadata']['category']}")

    dataset_dict = dataset.to_dict()
    print(f"\n转换为字典 (问题数量): {len(dataset_dict['questions'])}")

    dataset_from_dict = EvaluationDataset.from_dict(dataset_dict)
    print(f"从字典恢复后，数据集名称一致: {dataset.name == dataset_from_dict.name}")

    return dataset


def example_workflow():
    """示例6: 完整工作流演示"""
    print("\n" + "=" * 60)
    print("示例6: 完整评估工作流")
    print("=" * 60)

    question = "Transformer模型的核心机制是什么？"
    answer = "Transformer模型的核心机制是自注意力（Self-Attention）机制..."

    print("1. 收集用户反馈")
    feedback = QAFeedback(
        question=question,
        answer=answer,
        rating=3,
        comment="部分内容不太准确",
        user_id="user-001",
        session_id="sess-001",
    )
    print(f"   反馈ID: {feedback.feedback_id}")
    print(f"   评分: {feedback.rating}/5")

    print("\n2. 自动计算评估指标")
    metrics = QAMetrics(
        citation_accuracy=0.75,
        faithfulness=0.70,
        answer_relevance=0.90,
        completeness=0.80,
    )
    print(f"   引用准确率: {metrics.citation_accuracy}")
    print(f"   忠实度: {metrics.faithfulness}")
    print(f"   综合评分: {metrics.overall_score:.4f}")

    print("\n3. 创建评估记录")
    record = EvaluationRecord(
        question=question,
        answer=answer,
        metrics=metrics,
        feedback_id=feedback.feedback_id,
        evaluator="auto",
    )
    print(f"   记录ID: {record.record_id}")
    print(f"   评估者: {record.evaluator}")

    print("\n4. 检测到Bad Case（评分低且忠实度差）")
    if feedback.rating <= 3 and metrics.faithfulness < 0.8:
        bad_case = BadCase(
            question=question,
            answer=answer,
            issue_type=IssueType.HALLUCINATION,
            severity=SeverityLevel.MEDIUM,
            status=BadCaseStatus.NEW,
            notes=f"用户评分{feedback.rating}，忠实度{metrics.faithfulness}",
        )
        print(f"   Bad Case ID: {bad_case.case_id}")
        print(f"   问题类型: {bad_case.issue_type.value}")
        print(f"   严重程度: {bad_case.severity.value}")

    print("\n5. 将问题加入评估数据集用于回归测试")
    print("   已加入评测数据集")

    print("\n工作流完成！")


if __name__ == "__main__":
    example_qa_feedback()
    example_qa_metrics()
    example_evaluation_record()
    example_bad_case()
    example_evaluation_dataset()
    example_workflow()

    print("\n" + "=" * 60)
    print("所有示例运行完成！")
    print("=" * 60)
