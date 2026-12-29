"""
端到端答案质量评测模块
支持 Citation Accuracy、Faithfulness、Answer Relevance 等指标
"""

import re
import sys
from typing import Any, Dict, List, Optional

sys.path.insert(0, '.')

from services.search.search_service import SearchResult


class AnswerEvaluator:
    """端到端答案质量评测"""

    def evaluate_citation_accuracy(
        self,
        answer: str,
        sources: List[SearchResult],
    ) -> Dict[str, Any]:
        """评测引用准确性"""
        cited_refs = set()
        for match in re.finditer(r'[（(]?文档(\d+)[）)]?', answer):
            cited_refs.add(int(match.group(1)))

        total_citations = len(cited_refs)
        valid_citations = sum(
            1 for ref in cited_refs if 1 <= ref <= len(sources)
        )

        return {
            "total_citations": total_citations,
            "valid_citations": valid_citations,
            "accuracy": valid_citations / total_citations if total_citations > 0 else 0.0,
            "invalid_refs": list(cited_refs - set(range(1, len(sources) + 1))),
            "unused_refs": list(set(range(1, len(sources) + 1)) - cited_refs),
        }

    def evaluate_faithfulness(
        self,
        answer: str,
        context: str,
    ) -> Dict[str, Any]:
        """评测答案忠实度（简化版）"""
        answer_tokens = set(re.findall(r'[^，。！？\s]{2,10}', answer))
        context_tokens = set(re.findall(r'[^，。！？\s]{2,10}', context))

        overlap = len(answer_tokens & context_tokens)
        coverage = overlap / len(answer_tokens) if answer_tokens else 0.0

        return {
            "entity_overlap": overlap,
            "answer_entities": len(answer_tokens),
            "context_entities": len(context_tokens),
            "faithfulness_score": coverage,
        }

    def evaluate_relevance(
        self,
        answer: str,
        question: str,
    ) -> Dict[str, Any]:
        """评测答案相关性"""
        answer_lower = answer.lower()
        question_lower = question.lower()

        question_keywords = set(re.findall(r'[a-zA-Z\u4e00-\u9fa5]{2,}', question_lower))
        answer_keywords = set(re.findall(r'[a-zA-Z\u4e00-\u9fa5]{2,}', answer_lower))

        matched_keywords = question_keywords & answer_keywords
        relevance = len(matched_keywords) / len(question_keywords) if question_keywords else 0.0

        has_answer_pattern = any(
            pattern in answer_lower for pattern in ['是', '否', '包含', '包括', '方法是', '结论是', '结果是', '根据']
        )

        return {
            "matched_keywords": len(matched_keywords),
            "total_question_keywords": len(question_keywords),
            "relevance_score": relevance,
            "has_answer_pattern": has_answer_pattern,
        }

    def evaluate(
        self,
        answer: str,
        question: str,
        sources: List[SearchResult],
    ) -> Dict[str, Any]:
        """综合评测"""
        context = "\n".join(source.content for source in sources)

        citation_result = self.evaluate_citation_accuracy(answer, sources)
        faithfulness_result = self.evaluate_faithfulness(answer, context)
        relevance_result = self.evaluate_relevance(answer, question)

        return {
            "citation_accuracy": citation_result,
            "faithfulness": faithfulness_result,
            "relevance": relevance_result,
            "overall_score": (
                citation_result["accuracy"] * 0.4
                + faithfulness_result["faithfulness_score"] * 0.3
                + relevance_result["relevance_score"] * 0.3
            ),
        }


def evaluate_answer(
    answer: str,
    question: str,
    sources: List[SearchResult],
) -> Dict[str, Any]:
    """便捷函数：综合评测"""
    evaluator = AnswerEvaluator()
    return evaluator.evaluate(answer, question, sources)


if __name__ == "__main__":
    from pprint import pprint

    class MockSearchResult:
        def __init__(self, chunk_id, file_id, content, score, metadata, file_metadata):
            self.chunk_id = chunk_id
            self.file_id = file_id
            self.content = content
            self.score = score
            self.metadata = metadata
            self.file_metadata = file_metadata

    sample_sources = [
        MockSearchResult(
            chunk_id="test_1",
            file_id="file_1",
            content="Transformer 模型由 Google 在 2017 年提出，使用自注意力机制。",
            score=0.9,
            metadata=None,
            file_metadata={"filename": "paper1.pdf"},
        ),
        MockSearchResult(
            chunk_id="test_2",
            file_id="file_2",
            content="BERT 模型基于 Transformer 的编码器部分，由 Devlin 等人提出。",
            score=0.8,
            metadata=None,
            file_metadata={"filename": "paper2.pdf"},
        ),
    ]

    sample_answer = "Transformer 模型由 Google 在 2017 年提出（文档1），使用自注意力机制。BERT 基于其编码器（文档2）。"
    sample_question = "Transformer 和 BERT 是什么关系？"

    result = evaluate_answer(sample_answer, sample_question, sample_sources)
    pprint(result)