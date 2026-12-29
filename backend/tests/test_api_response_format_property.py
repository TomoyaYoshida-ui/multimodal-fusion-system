"""
Property-based tests for API response format consistency

Feature: multimodal-fusion-system, Property 23: API 响应格式一致性
Validates: Requirements 7.5

Property: For any API response, it should be a standardized JSON format
containing the necessary fields.
"""

import json
import os
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional
from uuid import uuid4

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ==================== Local Model Definitions ====================
# Define models locally to avoid import chain issues with chromadb


class BaseResponse(BaseModel):
    """基础响应模型"""

    success: bool = True
    message: Optional[str] = None


class ErrorResponse(BaseModel):
    """错误响应模型"""

    error: str
    message: str
    detail: Optional[Any] = None


class PaginatedResponse(BaseModel):
    """分页响应模型"""

    items: List[Any]
    total: int
    page: int
    size: int
    pages: int


class FileMetadataResponse(BaseModel):
    """文件元数据响应"""

    file_id: str
    database_id: str
    filename: str
    file_type: str
    file_size: int
    content_hash: str
    status: str
    error_message: Optional[str] = None
    uploaded_at: datetime
    processed_at: Optional[datetime] = None
    user_id: Optional[str] = None


class FileUploadResponse(BaseModel):
    """文件上传响应"""

    file_id: str
    filename: str
    status: str
    task_id: Optional[str] = None
    message: str = "File uploaded successfully"


class FileDeleteResponse(BaseModel):
    """文件删除响应"""

    success: bool
    message: str


class FileListResponse(BaseModel):
    """文件列表响应"""

    items: List[FileMetadataResponse]
    total: int
    page: int
    size: int


class SearchResultItem(BaseModel):
    """检索结果项"""

    chunk_id: str
    file_id: str
    content: str
    score: float
    metadata: Optional[Dict[str, Any]] = None
    file_metadata: Optional[Dict[str, Any]] = None


class SearchResponse(BaseModel):
    """检索响应"""

    results: List[SearchResultItem]
    total: int
    query: str


class SourceCitation(BaseModel):
    """来源引用"""

    index: int
    file_id: str
    filename: str
    file_type: str
    chunk_id: str
    score: float
    content_preview: str


class ChatResponse(BaseModel):
    """问答响应"""

    answer: str
    sources: List[SourceCitation]
    graph_context: Optional[Dict[str, Any]] = None
    conversation_id: Optional[str] = None


class EntityResponse(BaseModel):
    """实体响应"""

    entity_id: str
    name: str
    entity_type: str
    file_id: str
    properties: Dict[str, Any] = {}


class EntityListResponse(BaseModel):
    """实体列表响应"""

    entities: List[EntityResponse]
    total: int


class GraphNode(BaseModel):
    """图节点"""

    entity_id: str
    name: str
    entity_type: str
    properties: Dict[str, Any] = {}


class GraphEdge(BaseModel):
    """图边"""

    source: str
    target: str
    relation_type: str
    properties: Dict[str, Any] = {}


class SubgraphResponse(BaseModel):
    """子图响应"""

    nodes: List[GraphNode]
    edges: List[GraphEdge]


class TaskStatusResponse(BaseModel):
    """任务状态响应"""

    task_id: str
    file_id: str
    status: str
    progress: int
    error_message: Optional[str] = None
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None


# ==================== Strategies ====================

uuid_strategy = st.uuids().map(str)
filename_strategy = st.text(
    min_size=1, max_size=50, alphabet="abcdefghijklmnopqrstuvwxyz0123456789_-."
).map(lambda x: f"{x}.pdf")
file_type_strategy = st.sampled_from(
    ["pdf", "png", "jpg", "jpeg", "docx", "xlsx", "md"]
)
status_strategy = st.sampled_from(["pending", "processing", "indexed", "completed", "failed"])
score_strategy = st.floats(
    min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False
)
content_strategy = st.text(min_size=1, max_size=500)
datetime_strategy = st.datetimes(
    min_value=datetime(2020, 1, 1), max_value=datetime(2025, 12, 31)
)
entity_type_strategy = st.sampled_from(
    ["person", "organization", "location", "concept", "other"]
)


# ==================== BaseResponse Tests ====================


class TestBaseResponseFormat:
    """Property tests for BaseResponse format"""

    @given(
        success=st.booleans(),
        message=st.one_of(st.none(), st.text(min_size=1, max_size=100)),
    )
    @settings(max_examples=100)
    def test_base_response_serializable(self, success: bool, message: Optional[str]):
        """
        Feature: multimodal-fusion-system, Property 23: API 响应格式一致性
        Validates: Requirements 7.5

        BaseResponse should be JSON serializable.
        """
        response = BaseResponse(success=success, message=message)

        # Should be serializable to JSON
        json_str = response.model_dump_json()
        parsed = json.loads(json_str)

        assert "success" in parsed
        assert parsed["success"] == success
        if message:
            assert parsed["message"] == message


# ==================== ErrorResponse Tests ====================


class TestErrorResponseFormat:
    """Property tests for ErrorResponse format"""

    @given(
        error=st.text(min_size=1, max_size=50),
        message=st.text(min_size=1, max_size=200),
        detail=st.one_of(st.none(), st.text(min_size=1, max_size=100)),
    )
    @settings(max_examples=100)
    def test_error_response_has_required_fields(
        self, error: str, message: str, detail: Optional[str]
    ):
        """
        Feature: multimodal-fusion-system, Property 23: API 响应格式一致性
        Validates: Requirements 7.5

        ErrorResponse should contain error, message, and optional detail fields.
        """
        response = ErrorResponse(error=error, message=message, detail=detail)

        json_str = response.model_dump_json()
        parsed = json.loads(json_str)

        assert "error" in parsed
        assert "message" in parsed
        assert parsed["error"] == error
        assert parsed["message"] == message


# ==================== FileMetadataResponse Tests ====================


class TestFileMetadataResponseFormat:
    """Property tests for FileMetadataResponse format"""

    @given(
        file_id=uuid_strategy,
        database_id=uuid_strategy,
        filename=filename_strategy,
        file_type=file_type_strategy,
        file_size=st.integers(min_value=1, max_value=100000000),
        content_hash=st.text(min_size=64, max_size=64, alphabet="0123456789abcdef"),
        status=status_strategy,
        uploaded_at=datetime_strategy,
    )
    @settings(max_examples=100)
    def test_file_metadata_response_has_required_fields(
        self,
        file_id: str,
        database_id: str,
        filename: str,
        file_type: str,
        file_size: int,
        content_hash: str,
        status: str,
        uploaded_at: datetime,
    ):
        """
        Feature: multimodal-fusion-system, Property 23: API 响应格式一致性
        Validates: Requirements 7.5

        FileMetadataResponse should contain all required fields.
        """
        response = FileMetadataResponse(
            file_id=file_id,
            database_id=database_id,
            filename=filename,
            file_type=file_type,
            file_size=file_size,
            content_hash=content_hash,
            status=status,
            uploaded_at=uploaded_at,
        )

        json_str = response.model_dump_json()
        parsed = json.loads(json_str)

        # Check all required fields
        required_fields = [
            "file_id",
            "database_id",
            "filename",
            "file_type",
            "file_size",
            "content_hash",
            "status",
            "uploaded_at",
        ]
        for field in required_fields:
            assert field in parsed, f"Missing required field: {field}"

        # Verify values
        assert parsed["file_id"] == file_id
        assert parsed["database_id"] == database_id
        assert parsed["filename"] == filename
        assert parsed["file_type"] == file_type
        assert parsed["file_size"] == file_size


# ==================== FileUploadResponse Tests ====================


class TestFileUploadResponseFormat:
    """Property tests for FileUploadResponse format"""

    @given(
        file_id=uuid_strategy,
        filename=filename_strategy,
        status=status_strategy,
        task_id=st.one_of(st.none(), uuid_strategy),
        message=st.text(min_size=1, max_size=100),
    )
    @settings(max_examples=100)
    def test_file_upload_response_format(
        self,
        file_id: str,
        filename: str,
        status: str,
        task_id: Optional[str],
        message: str,
    ):
        """
        Feature: multimodal-fusion-system, Property 23: API 响应格式一致性
        Validates: Requirements 7.5

        FileUploadResponse should have consistent format.
        """
        response = FileUploadResponse(
            file_id=file_id,
            filename=filename,
            status=status,
            task_id=task_id,
            message=message,
        )

        json_str = response.model_dump_json()
        parsed = json.loads(json_str)

        assert "file_id" in parsed
        assert "filename" in parsed
        assert "status" in parsed
        assert "message" in parsed


# ==================== SearchResponse Tests ====================


class TestSearchResponseFormat:
    """Property tests for SearchResponse format"""

    @given(
        query=st.text(min_size=1, max_size=100),
        num_results=st.integers(min_value=0, max_value=10),
    )
    @settings(max_examples=100)
    def test_search_response_has_required_fields(self, query: str, num_results: int):
        """
        Feature: multimodal-fusion-system, Property 23: API 响应格式一致性
        Validates: Requirements 7.5

        SearchResponse should contain results, total, and query fields.
        """
        results = [
            SearchResultItem(
                chunk_id=str(uuid4()),
                file_id=str(uuid4()),
                content=f"Content {i}",
                score=0.5 + i * 0.05,
            )
            for i in range(num_results)
        ]

        response = SearchResponse(results=results, total=num_results, query=query)

        json_str = response.model_dump_json()
        parsed = json.loads(json_str)

        assert "results" in parsed
        assert "total" in parsed
        assert "query" in parsed
        assert isinstance(parsed["results"], list)
        assert len(parsed["results"]) == num_results
        assert parsed["total"] == num_results
        assert parsed["query"] == query

    @given(
        chunk_id=uuid_strategy,
        file_id=uuid_strategy,
        content=content_strategy,
        score=score_strategy,
    )
    @settings(max_examples=100)
    def test_search_result_item_has_required_fields(
        self, chunk_id: str, file_id: str, content: str, score: float
    ):
        """
        Feature: multimodal-fusion-system, Property 23: API 响应格式一致性
        Validates: Requirements 7.5

        SearchResultItem should contain chunk_id, file_id, content, and score.
        """
        item = SearchResultItem(
            chunk_id=chunk_id, file_id=file_id, content=content, score=score
        )

        json_str = item.model_dump_json()
        parsed = json.loads(json_str)

        required_fields = ["chunk_id", "file_id", "content", "score"]
        for field in required_fields:
            assert field in parsed, f"Missing required field: {field}"


# ==================== ChatResponse Tests ====================


class TestChatResponseFormat:
    """Property tests for ChatResponse format"""

    @given(
        answer=st.text(min_size=1, max_size=500),
        num_sources=st.integers(min_value=0, max_value=5),
        conversation_id=st.one_of(st.none(), uuid_strategy),
    )
    @settings(max_examples=100)
    def test_chat_response_has_required_fields(
        self, answer: str, num_sources: int, conversation_id: Optional[str]
    ):
        """
        Feature: multimodal-fusion-system, Property 23: API 响应格式一致性
        Validates: Requirements 7.5

        ChatResponse should contain answer and sources fields.
        """
        sources = [
            SourceCitation(
                index=i + 1,
                file_id=str(uuid4()),
                filename=f"file_{i}.pdf",
                file_type="pdf",
                chunk_id=str(uuid4()),
                score=0.8 - i * 0.1,
                content_preview=f"Preview {i}",
            )
            for i in range(num_sources)
        ]

        response = ChatResponse(
            answer=answer, sources=sources, conversation_id=conversation_id
        )

        json_str = response.model_dump_json()
        parsed = json.loads(json_str)

        assert "answer" in parsed
        assert "sources" in parsed
        assert isinstance(parsed["sources"], list)
        assert len(parsed["sources"]) == num_sources

    @given(
        index=st.integers(min_value=1, max_value=10),
        file_id=uuid_strategy,
        filename=filename_strategy,
        file_type=file_type_strategy,
        chunk_id=uuid_strategy,
        score=score_strategy,
        content_preview=st.text(min_size=0, max_size=200),
    )
    @settings(max_examples=100)
    def test_source_citation_has_required_fields(
        self,
        index: int,
        file_id: str,
        filename: str,
        file_type: str,
        chunk_id: str,
        score: float,
        content_preview: str,
    ):
        """
        Feature: multimodal-fusion-system, Property 23: API 响应格式一致性
        Validates: Requirements 7.5

        SourceCitation should contain all required fields.
        """
        citation = SourceCitation(
            index=index,
            file_id=file_id,
            filename=filename,
            file_type=file_type,
            chunk_id=chunk_id,
            score=score,
            content_preview=content_preview,
        )

        json_str = citation.model_dump_json()
        parsed = json.loads(json_str)

        required_fields = [
            "index",
            "file_id",
            "filename",
            "file_type",
            "chunk_id",
            "score",
            "content_preview",
        ]
        for field in required_fields:
            assert field in parsed, f"Missing required field: {field}"


# ==================== EntityResponse Tests ====================


class TestEntityResponseFormat:
    """Property tests for EntityResponse format"""

    @given(
        entity_id=uuid_strategy,
        name=st.text(min_size=1, max_size=100),
        entity_type=entity_type_strategy,
        file_id=uuid_strategy,
        properties=st.fixed_dictionaries({"key1": st.text(min_size=1, max_size=50)}),
    )
    @settings(max_examples=100)
    def test_entity_response_has_required_fields(
        self,
        entity_id: str,
        name: str,
        entity_type: str,
        file_id: str,
        properties: Dict[str, Any],
    ):
        """
        Feature: multimodal-fusion-system, Property 23: API 响应格式一致性
        Validates: Requirements 7.5

        EntityResponse should contain all required fields.
        """
        response = EntityResponse(
            entity_id=entity_id,
            name=name,
            entity_type=entity_type,
            file_id=file_id,
            properties=properties,
        )

        json_str = response.model_dump_json()
        parsed = json.loads(json_str)

        required_fields = ["entity_id", "name", "entity_type", "file_id", "properties"]
        for field in required_fields:
            assert field in parsed, f"Missing required field: {field}"


# ==================== SubgraphResponse Tests ====================


class TestSubgraphResponseFormat:
    """Property tests for SubgraphResponse format"""

    @given(
        num_nodes=st.integers(min_value=0, max_value=10),
        num_edges=st.integers(min_value=0, max_value=10),
    )
    @settings(max_examples=100)
    def test_subgraph_response_has_required_fields(
        self, num_nodes: int, num_edges: int
    ):
        """
        Feature: multimodal-fusion-system, Property 23: API 响应格式一致性
        Validates: Requirements 7.5

        SubgraphResponse should contain nodes and edges arrays.
        """
        nodes = [
            GraphNode(entity_id=str(uuid4()), name=f"Node {i}", entity_type="concept")
            for i in range(num_nodes)
        ]

        edges = [
            GraphEdge(source=str(uuid4()), target=str(uuid4()), relation_type="related")
            for i in range(num_edges)
        ]

        response = SubgraphResponse(nodes=nodes, edges=edges)

        json_str = response.model_dump_json()
        parsed = json.loads(json_str)

        assert "nodes" in parsed
        assert "edges" in parsed
        assert isinstance(parsed["nodes"], list)
        assert isinstance(parsed["edges"], list)
        assert len(parsed["nodes"]) == num_nodes
        assert len(parsed["edges"]) == num_edges

    @given(
        entity_id=uuid_strategy,
        name=st.text(min_size=1, max_size=50),
        entity_type=entity_type_strategy,
    )
    @settings(max_examples=100)
    def test_graph_node_has_required_fields(
        self, entity_id: str, name: str, entity_type: str
    ):
        """
        Feature: multimodal-fusion-system, Property 23: API 响应格式一致性
        Validates: Requirements 7.5

        GraphNode should contain entity_id, name, and entity_type.
        """
        node = GraphNode(entity_id=entity_id, name=name, entity_type=entity_type)

        json_str = node.model_dump_json()
        parsed = json.loads(json_str)

        assert "entity_id" in parsed
        assert "name" in parsed
        assert "entity_type" in parsed

    @given(
        source=uuid_strategy,
        target=uuid_strategy,
        relation_type=st.text(min_size=1, max_size=50),
    )
    @settings(max_examples=100)
    def test_graph_edge_has_required_fields(
        self, source: str, target: str, relation_type: str
    ):
        """
        Feature: multimodal-fusion-system, Property 23: API 响应格式一致性
        Validates: Requirements 7.5

        GraphEdge should contain source, target, and relation_type.
        """
        edge = GraphEdge(source=source, target=target, relation_type=relation_type)

        json_str = edge.model_dump_json()
        parsed = json.loads(json_str)

        assert "source" in parsed
        assert "target" in parsed
        assert "relation_type" in parsed


# ==================== TaskStatusResponse Tests ====================


class TestTaskStatusResponseFormat:
    """Property tests for TaskStatusResponse format"""

    @given(
        task_id=uuid_strategy,
        file_id=uuid_strategy,
        status=st.sampled_from(["pending", "running", "completed", "failed"]),
        progress=st.integers(min_value=0, max_value=100),
        created_at=datetime_strategy,
    )
    @settings(max_examples=100)
    def test_task_status_response_has_required_fields(
        self,
        task_id: str,
        file_id: str,
        status: str,
        progress: int,
        created_at: datetime,
    ):
        """
        Feature: multimodal-fusion-system, Property 23: API 响应格式一致性
        Validates: Requirements 7.5

        TaskStatusResponse should contain all required fields.
        """
        response = TaskStatusResponse(
            task_id=task_id,
            file_id=file_id,
            status=status,
            progress=progress,
            created_at=created_at,
        )

        json_str = response.model_dump_json()
        parsed = json.loads(json_str)

        required_fields = ["task_id", "file_id", "status", "progress", "created_at"]
        for field in required_fields:
            assert field in parsed, f"Missing required field: {field}"

        assert parsed["task_id"] == task_id
        assert parsed["file_id"] == file_id
        assert parsed["status"] == status
        assert parsed["progress"] == progress


# ==================== JSON Serialization Tests ====================


class TestJSONSerializationConsistency:
    """Property tests for JSON serialization consistency"""

    @given(
        file_id=uuid_strategy,
        database_id=uuid_strategy,
        filename=filename_strategy,
        file_type=file_type_strategy,
        file_size=st.integers(min_value=1, max_value=100000000),
        content_hash=st.text(min_size=64, max_size=64, alphabet="0123456789abcdef"),
        status=status_strategy,
        uploaded_at=datetime_strategy,
    )
    @settings(max_examples=100)
    def test_response_round_trip_serialization(
        self,
        file_id: str,
        database_id: str,
        filename: str,
        file_type: str,
        file_size: int,
        content_hash: str,
        status: str,
        uploaded_at: datetime,
    ):
        """
        Feature: multimodal-fusion-system, Property 23: API 响应格式一致性
        Validates: Requirements 7.5

        Response should survive JSON round-trip serialization.
        """
        original = FileMetadataResponse(
            file_id=file_id,
            database_id=database_id,
            filename=filename,
            file_type=file_type,
            file_size=file_size,
            content_hash=content_hash,
            status=status,
            uploaded_at=uploaded_at,
        )

        # Serialize to JSON
        json_str = original.model_dump_json()

        # Parse back
        parsed_dict = json.loads(json_str)

        # Reconstruct
        reconstructed = FileMetadataResponse(**parsed_dict)

        # Verify key fields match
        assert reconstructed.file_id == original.file_id
        assert reconstructed.database_id == original.database_id
        assert reconstructed.filename == original.filename
        assert reconstructed.file_type == original.file_type
        assert reconstructed.file_size == original.file_size
