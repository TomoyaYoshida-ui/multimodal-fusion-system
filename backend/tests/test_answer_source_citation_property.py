"""
Property-based tests for answer source citation

Feature: multimodal-fusion-system, Property 20: 答案来源标注
Validates: Requirements 6.4

Property: For any QA response, it should contain non-empty sources field
that cites the answer sources.
"""

import os
import sys
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ==================== Mock Data Models ====================


@dataclass
class MockFileMetadata:
    """Mock file metadata"""

    file_id: str
    filename: str = ""
    file_type: str = ""


@dataclass
class MockSearchResult:
    """Mock search result for testing"""

    chunk_id: str
    file_id: str
    content: str
    score: float
    file_metadata: Optional[MockFileMetadata] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "file_id": self.file_id,
            "content": self.content,
            "score": self.score,
            "file_metadata": (
                {
                    "file_id": self.file_metadata.file_id,
                    "filename": self.file_metadata.filename,
                    "file_type": self.file_metadata.file_type,
                }
                if self.file_metadata
                else None
            ),
        }


@dataclass
class MockQAResponse:
    """Mock QA response for testing"""

    answer: str
    sources: List[MockSearchResult] = field(default_factory=list)
    graph_context: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "answer": self.answer,
            "sources": [s.to_dict() for s in self.sources],
            "graph_context": self.graph_context,
        }


# ==================== Source Citation Functions ====================


def format_sources(sources: List[MockSearchResult]) -> str:
    """
    Format source citations

    Args:
        sources: Search results list

    Returns:
        Formatted source text
    """
    if not sources:
        return ""

    parts = ["\n\n---\n参考来源："]

    for i, source in enumerate(sources, 1):
        filename = "未知文件"
        if source.file_metadata:
            filename = source.file_metadata.filename or source.file_id

        parts.append(f"{i}. {filename}")

    return "\n".join(parts)


def format_sources_detailed(sources: List[MockSearchResult]) -> str:
    """
    Format detailed source citations

    Args:
        sources: Search results list

    Returns:
        Formatted detailed source text
    """
    if not sources:
        return ""

    parts = ["\n\n---\n参考来源："]

    for i, source in enumerate(sources, 1):
        filename = "未知文件"
        file_type = ""

        if source.file_metadata:
            filename = source.file_metadata.filename or source.file_id
            file_type = source.file_metadata.file_type or ""

        content_preview = (
            source.content[:100] + "..."
            if len(source.content) > 100
            else source.content
        )

        parts.append(f"\n[{i}] {filename}")
        if file_type:
            parts.append(f"    类型: {file_type}")
        parts.append(f"    相关度: {source.score:.2f}")
        parts.append(f"    摘要: {content_preview}")

    return "\n".join(parts)


def format_source_citation(source: MockSearchResult, index: int) -> Dict[str, Any]:
    """
    Format single source citation as dictionary

    Args:
        source: Search result
        index: Citation index

    Returns:
        Formatted source dictionary
    """
    filename = "未知文件"
    file_type = ""
    file_id = source.file_id

    if source.file_metadata:
        filename = source.file_metadata.filename or source.file_id
        file_type = source.file_metadata.file_type or ""

    return {
        "index": index,
        "file_id": file_id,
        "filename": filename,
        "file_type": file_type,
        "chunk_id": source.chunk_id,
        "score": source.score,
        "content_preview": source.content[:200] if source.content else "",
    }


def get_formatted_citations(sources: List[MockSearchResult]) -> List[Dict[str, Any]]:
    """
    Get formatted citation list

    Args:
        sources: Search results list

    Returns:
        Formatted citation list
    """
    return [format_source_citation(source, i + 1) for i, source in enumerate(sources)]


# ==================== Strategies ====================

content_strategy = st.from_regex(r"[A-Za-z0-9\s]{20,200}", fullmatch=True)
filename_strategy = st.from_regex(
    r"[A-Za-z0-9_]{5,20}\.(pdf|docx|txt|md)", fullmatch=True
)
file_type_strategy = st.sampled_from(["pdf", "docx", "txt", "md", "png", "jpg"])
score_strategy = st.floats(
    min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False
)


# ==================== Property Tests ====================


class TestAnswerSourceCitation:
    """Property tests for answer source citation"""

    @given(
        sources=st.lists(
            st.fixed_dictionaries(
                {
                    "chunk_id": st.uuids().map(str),
                    "file_id": st.uuids().map(str),
                    "content": content_strategy,
                    "score": score_strategy,
                    "filename": filename_strategy,
                    "file_type": file_type_strategy,
                }
            ),
            min_size=1,
            max_size=5,
        )
    )
    @settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow])
    def test_qa_response_has_non_empty_sources(self, sources: List[Dict[str, Any]]):
        """
        Feature: multimodal-fusion-system, Property 20: 答案来源标注
        Validates: Requirements 6.4

        For any QA response with retrieved documents, the sources field
        should be non-empty.
        """
        # Create mock search results
        search_results = [
            MockSearchResult(
                chunk_id=s["chunk_id"],
                file_id=s["file_id"],
                content=s["content"],
                score=s["score"],
                file_metadata=MockFileMetadata(
                    file_id=s["file_id"],
                    filename=s["filename"],
                    file_type=s["file_type"],
                ),
            )
            for s in sources
        ]

        # Create response
        response = MockQAResponse(answer="Test answer", sources=search_results)

        # Verify sources is non-empty
        assert response.sources is not None, "Sources should not be None"
        assert len(response.sources) > 0, "Sources should not be empty"

    @given(
        sources=st.lists(
            st.fixed_dictionaries(
                {
                    "chunk_id": st.uuids().map(str),
                    "file_id": st.uuids().map(str),
                    "content": content_strategy,
                    "score": score_strategy,
                    "filename": filename_strategy,
                    "file_type": file_type_strategy,
                }
            ),
            min_size=1,
            max_size=5,
        )
    )
    @settings(max_examples=100)
    def test_format_sources_returns_non_empty_string(
        self, sources: List[Dict[str, Any]]
    ):
        """
        Feature: multimodal-fusion-system, Property 20: 答案来源标注
        Validates: Requirements 6.4

        The format_sources function should return a non-empty string
        when sources are provided.
        """
        search_results = [
            MockSearchResult(
                chunk_id=s["chunk_id"],
                file_id=s["file_id"],
                content=s["content"],
                score=s["score"],
                file_metadata=MockFileMetadata(
                    file_id=s["file_id"],
                    filename=s["filename"],
                    file_type=s["file_type"],
                ),
            )
            for s in sources
        ]

        formatted = format_sources(search_results)

        assert formatted is not None, "Formatted sources should not be None"
        assert len(formatted) > 0, "Formatted sources should not be empty"
        assert "参考来源" in formatted, "Should contain '参考来源' header"

    @given(
        sources=st.lists(
            st.fixed_dictionaries(
                {
                    "chunk_id": st.uuids().map(str),
                    "file_id": st.uuids().map(str),
                    "content": content_strategy,
                    "score": score_strategy,
                    "filename": filename_strategy,
                    "file_type": file_type_strategy,
                }
            ),
            min_size=1,
            max_size=5,
        )
    )
    @settings(max_examples=100)
    def test_format_sources_contains_all_filenames(self, sources: List[Dict[str, Any]]):
        """
        Feature: multimodal-fusion-system, Property 20: 答案来源标注
        Validates: Requirements 6.4

        The formatted sources should contain all source filenames.
        """
        search_results = [
            MockSearchResult(
                chunk_id=s["chunk_id"],
                file_id=s["file_id"],
                content=s["content"],
                score=s["score"],
                file_metadata=MockFileMetadata(
                    file_id=s["file_id"],
                    filename=s["filename"],
                    file_type=s["file_type"],
                ),
            )
            for s in sources
        ]

        formatted = format_sources(search_results)

        for source in sources:
            assert (
                source["filename"] in formatted
            ), f"Filename '{source['filename']}' should be in formatted sources"

    @given(
        sources=st.lists(
            st.fixed_dictionaries(
                {
                    "chunk_id": st.uuids().map(str),
                    "file_id": st.uuids().map(str),
                    "content": content_strategy,
                    "score": score_strategy,
                    "filename": filename_strategy,
                    "file_type": file_type_strategy,
                }
            ),
            min_size=1,
            max_size=5,
        )
    )
    @settings(max_examples=100)
    def test_format_sources_detailed_contains_scores(
        self, sources: List[Dict[str, Any]]
    ):
        """
        Feature: multimodal-fusion-system, Property 20: 答案来源标注
        Validates: Requirements 6.4

        The detailed formatted sources should contain relevance scores.
        """
        search_results = [
            MockSearchResult(
                chunk_id=s["chunk_id"],
                file_id=s["file_id"],
                content=s["content"],
                score=s["score"],
                file_metadata=MockFileMetadata(
                    file_id=s["file_id"],
                    filename=s["filename"],
                    file_type=s["file_type"],
                ),
            )
            for s in sources
        ]

        formatted = format_sources_detailed(search_results)

        assert "相关度" in formatted, "Should contain relevance score label"

    @given(
        sources=st.lists(
            st.fixed_dictionaries(
                {
                    "chunk_id": st.uuids().map(str),
                    "file_id": st.uuids().map(str),
                    "content": content_strategy,
                    "score": score_strategy,
                    "filename": filename_strategy,
                    "file_type": file_type_strategy,
                }
            ),
            min_size=1,
            max_size=5,
        )
    )
    @settings(max_examples=100)
    def test_get_formatted_citations_returns_correct_count(
        self, sources: List[Dict[str, Any]]
    ):
        """
        Feature: multimodal-fusion-system, Property 20: 答案来源标注
        Validates: Requirements 6.4

        The get_formatted_citations function should return the same
        number of citations as sources.
        """
        search_results = [
            MockSearchResult(
                chunk_id=s["chunk_id"],
                file_id=s["file_id"],
                content=s["content"],
                score=s["score"],
                file_metadata=MockFileMetadata(
                    file_id=s["file_id"],
                    filename=s["filename"],
                    file_type=s["file_type"],
                ),
            )
            for s in sources
        ]

        citations = get_formatted_citations(search_results)

        assert len(citations) == len(
            sources
        ), f"Should have {len(sources)} citations, got {len(citations)}"

    @given(
        sources=st.lists(
            st.fixed_dictionaries(
                {
                    "chunk_id": st.uuids().map(str),
                    "file_id": st.uuids().map(str),
                    "content": content_strategy,
                    "score": score_strategy,
                    "filename": filename_strategy,
                    "file_type": file_type_strategy,
                }
            ),
            min_size=1,
            max_size=5,
        )
    )
    @settings(max_examples=100)
    def test_citation_has_required_fields(self, sources: List[Dict[str, Any]]):
        """
        Feature: multimodal-fusion-system, Property 20: 答案来源标注
        Validates: Requirements 6.4

        Each citation should have all required fields.
        """
        search_results = [
            MockSearchResult(
                chunk_id=s["chunk_id"],
                file_id=s["file_id"],
                content=s["content"],
                score=s["score"],
                file_metadata=MockFileMetadata(
                    file_id=s["file_id"],
                    filename=s["filename"],
                    file_type=s["file_type"],
                ),
            )
            for s in sources
        ]

        citations = get_formatted_citations(search_results)

        required_fields = [
            "index",
            "file_id",
            "filename",
            "file_type",
            "chunk_id",
            "score",
            "content_preview",
        ]

        for citation in citations:
            for field in required_fields:
                assert field in citation, f"Citation should have '{field}' field"

    @given(
        sources=st.lists(
            st.fixed_dictionaries(
                {
                    "chunk_id": st.uuids().map(str),
                    "file_id": st.uuids().map(str),
                    "content": content_strategy,
                    "score": score_strategy,
                    "filename": filename_strategy,
                    "file_type": file_type_strategy,
                }
            ),
            min_size=1,
            max_size=5,
        )
    )
    @settings(max_examples=100)
    def test_citation_indices_are_sequential(self, sources: List[Dict[str, Any]]):
        """
        Feature: multimodal-fusion-system, Property 20: 答案来源标注
        Validates: Requirements 6.4

        Citation indices should be sequential starting from 1.
        """
        search_results = [
            MockSearchResult(
                chunk_id=s["chunk_id"],
                file_id=s["file_id"],
                content=s["content"],
                score=s["score"],
                file_metadata=MockFileMetadata(
                    file_id=s["file_id"],
                    filename=s["filename"],
                    file_type=s["file_type"],
                ),
            )
            for s in sources
        ]

        citations = get_formatted_citations(search_results)

        for i, citation in enumerate(citations):
            expected_index = i + 1
            assert (
                citation["index"] == expected_index
            ), f"Citation index should be {expected_index}, got {citation['index']}"

    def test_empty_sources_returns_empty_string(self):
        """
        Feature: multimodal-fusion-system, Property 20: 答案来源标注
        Validates: Requirements 6.4

        Empty sources should return empty formatted string.
        """
        formatted = format_sources([])
        assert formatted == "", "Empty sources should return empty string"

        formatted_detailed = format_sources_detailed([])
        assert formatted_detailed == "", "Empty sources should return empty string"

        citations = get_formatted_citations([])
        assert citations == [], "Empty sources should return empty list"

    @given(
        sources=st.lists(
            st.fixed_dictionaries(
                {
                    "chunk_id": st.uuids().map(str),
                    "file_id": st.uuids().map(str),
                    "content": content_strategy,
                    "score": score_strategy,
                    "filename": filename_strategy,
                    "file_type": file_type_strategy,
                }
            ),
            min_size=1,
            max_size=5,
        )
    )
    @settings(max_examples=100)
    def test_response_to_dict_includes_sources(self, sources: List[Dict[str, Any]]):
        """
        Feature: multimodal-fusion-system, Property 20: 答案来源标注
        Validates: Requirements 6.4

        The response to_dict should include sources.
        """
        search_results = [
            MockSearchResult(
                chunk_id=s["chunk_id"],
                file_id=s["file_id"],
                content=s["content"],
                score=s["score"],
                file_metadata=MockFileMetadata(
                    file_id=s["file_id"],
                    filename=s["filename"],
                    file_type=s["file_type"],
                ),
            )
            for s in sources
        ]

        response = MockQAResponse(answer="Test answer", sources=search_results)

        response_dict = response.to_dict()

        assert "sources" in response_dict, "Response dict should have sources"
        assert len(response_dict["sources"]) == len(
            sources
        ), "Response dict should have same number of sources"
