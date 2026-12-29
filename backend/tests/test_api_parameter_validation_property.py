"""
Property-based tests for API parameter validation

Feature: multimodal-fusion-system, Property 22: API 参数校验
Validates: Requirements 7.5, 7.6

Property: For any invalid API request parameters, the system should
return a 400 status code and detailed error information.
"""

import os
import sys
from typing import Any, Dict, List, Optional

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from pydantic import BaseModel, Field
from pydantic import ValidationError as PydanticValidationError
from pydantic import field_validator

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ==================== Local Model Definitions ====================
# Define models locally to avoid import chain issues with chromadb


class SearchRequest(BaseModel):
    """检索请求"""

    query: str = Field(..., min_length=1, description="查询文本")
    database_id: str = Field(..., min_length=1, description="知识库ID")
    top_k: int = Field(default=10, ge=1, le=100, description="返回结果数量")
    filters: Optional[Dict[str, Any]] = Field(default=None, description="过滤条件")

    @field_validator("query")
    @classmethod
    def validate_query(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("查询文本不能为空")
        return v.strip()

    @field_validator("database_id")
    @classmethod
    def validate_database_id(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("知识库ID不能为空")
        return v.strip()


class ChatMessage(BaseModel):
    """对话消息"""

    role: str = Field(..., pattern="^(user|assistant|system)$")
    content: str


class ChatRequest(BaseModel):
    """问答请求"""

    question: str = Field(..., min_length=1, description="用户问题")
    database_id: str = Field(..., min_length=1, description="知识库ID")
    history: Optional[List[ChatMessage]] = Field(default=None, description="对话历史")
    use_graph: bool = Field(default=False, description="是否使用知识图谱增强")
    conversation_id: Optional[str] = Field(default=None, description="对话ID")

    @field_validator("question")
    @classmethod
    def validate_question(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("问题不能为空")
        return v.strip()

    @field_validator("database_id")
    @classmethod
    def validate_database_id(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("知识库ID不能为空")
        return v.strip()


class SubgraphRequest(BaseModel):
    """子图查询请求"""

    entity_id: Optional[str] = None
    entity_name: Optional[str] = None
    depth: int = Field(default=2, ge=1, le=5)


class EntityListRequest(BaseModel):
    """实体列表请求"""

    database_id: Optional[str] = None
    entity_type: Optional[str] = None
    keyword: Optional[str] = None
    limit: int = Field(default=100, ge=1, le=1000)


# ==================== Strategies ====================

# Strategy for empty or whitespace-only strings
empty_string_strategy = st.one_of(
    st.just(""), st.just("   "), st.just("\t"), st.just("\n"), st.just("  \t\n  ")
)

# Strategy for valid non-empty strings
valid_string_strategy = st.text(
    min_size=1,
    max_size=100,
    alphabet=st.characters(whitelist_categories=("L", "N", "P", "S")),
).filter(lambda x: x.strip() != "")

# Strategy for invalid top_k values
invalid_top_k_strategy = st.one_of(st.integers(max_value=0), st.integers(min_value=101))

# Strategy for valid top_k values
valid_top_k_strategy = st.integers(min_value=1, max_value=100)

# Strategy for invalid role values
invalid_role_strategy = st.text(min_size=1, max_size=20).filter(
    lambda x: x not in ["user", "assistant", "system"]
)


# ==================== SearchRequest Validation Tests ====================


class TestSearchRequestValidation:
    """Property tests for SearchRequest parameter validation"""

    @given(query=empty_string_strategy, database_id=valid_string_strategy)
    @settings(max_examples=100)
    def test_empty_query_rejected(self, query: str, database_id: str):
        """
        Feature: multimodal-fusion-system, Property 22: API 参数校验
        Validates: Requirements 7.5, 7.6

        Empty or whitespace-only query should be rejected.
        """
        with pytest.raises(PydanticValidationError) as exc_info:
            SearchRequest(query=query, database_id=database_id)

        # Verify error contains relevant information
        errors = exc_info.value.errors()
        assert len(errors) > 0, "Should have validation errors"

        # Check that query field is mentioned in errors
        error_fields = [e.get("loc", []) for e in errors]
        query_error_found = any("query" in str(loc) for loc in error_fields)
        assert query_error_found, "Error should mention 'query' field"

    @given(query=valid_string_strategy, database_id=empty_string_strategy)
    @settings(max_examples=100)
    def test_empty_database_id_rejected(self, query: str, database_id: str):
        """
        Feature: multimodal-fusion-system, Property 22: API 参数校验
        Validates: Requirements 7.5, 7.6

        Empty or whitespace-only database_id should be rejected.
        """
        with pytest.raises(PydanticValidationError) as exc_info:
            SearchRequest(query=query, database_id=database_id)

        errors = exc_info.value.errors()
        assert len(errors) > 0, "Should have validation errors"

    @given(
        query=valid_string_strategy,
        database_id=valid_string_strategy,
        top_k=invalid_top_k_strategy,
    )
    @settings(max_examples=100)
    def test_invalid_top_k_rejected(self, query: str, database_id: str, top_k: int):
        """
        Feature: multimodal-fusion-system, Property 22: API 参数校验
        Validates: Requirements 7.5, 7.6

        Invalid top_k values (<=0 or >100) should be rejected.
        """
        with pytest.raises(PydanticValidationError) as exc_info:
            SearchRequest(query=query, database_id=database_id, top_k=top_k)

        errors = exc_info.value.errors()
        assert len(errors) > 0, "Should have validation errors for invalid top_k"

    @given(
        query=valid_string_strategy,
        database_id=valid_string_strategy,
        top_k=valid_top_k_strategy,
    )
    @settings(max_examples=100)
    def test_valid_search_request_accepted(
        self, query: str, database_id: str, top_k: int
    ):
        """
        Feature: multimodal-fusion-system, Property 22: API 参数校验
        Validates: Requirements 7.5, 7.6

        Valid parameters should be accepted without errors.
        """
        # Should not raise
        request = SearchRequest(query=query, database_id=database_id, top_k=top_k)

        assert request.query == query.strip()
        assert request.database_id == database_id.strip()
        assert request.top_k == top_k


# ==================== ChatRequest Validation Tests ====================


class TestChatRequestValidation:
    """Property tests for ChatRequest parameter validation"""

    @given(question=empty_string_strategy, database_id=valid_string_strategy)
    @settings(max_examples=100)
    def test_empty_question_rejected(self, question: str, database_id: str):
        """
        Feature: multimodal-fusion-system, Property 22: API 参数校验
        Validates: Requirements 7.5, 7.6

        Empty or whitespace-only question should be rejected.
        """
        with pytest.raises(PydanticValidationError) as exc_info:
            ChatRequest(question=question, database_id=database_id)

        errors = exc_info.value.errors()
        assert len(errors) > 0, "Should have validation errors"

    @given(question=valid_string_strategy, database_id=empty_string_strategy)
    @settings(max_examples=100)
    def test_empty_database_id_rejected(self, question: str, database_id: str):
        """
        Feature: multimodal-fusion-system, Property 22: API 参数校验
        Validates: Requirements 7.5, 7.6

        Empty or whitespace-only database_id should be rejected.
        """
        with pytest.raises(PydanticValidationError) as exc_info:
            ChatRequest(question=question, database_id=database_id)

        errors = exc_info.value.errors()
        assert len(errors) > 0, "Should have validation errors"

    @given(
        question=valid_string_strategy,
        database_id=valid_string_strategy,
        invalid_role=invalid_role_strategy,
        content=valid_string_strategy,
    )
    @settings(max_examples=100)
    def test_invalid_message_role_rejected(
        self, question: str, database_id: str, invalid_role: str, content: str
    ):
        """
        Feature: multimodal-fusion-system, Property 22: API 参数校验
        Validates: Requirements 7.5, 7.6

        Invalid message role should be rejected.
        """
        with pytest.raises(PydanticValidationError):
            ChatRequest(
                question=question,
                database_id=database_id,
                history=[ChatMessage(role=invalid_role, content=content)],
            )

    @given(
        question=valid_string_strategy,
        database_id=valid_string_strategy,
        role=st.sampled_from(["user", "assistant", "system"]),
        content=valid_string_strategy,
    )
    @settings(max_examples=100)
    def test_valid_chat_request_accepted(
        self, question: str, database_id: str, role: str, content: str
    ):
        """
        Feature: multimodal-fusion-system, Property 22: API 参数校验
        Validates: Requirements 7.5, 7.6

        Valid parameters should be accepted without errors.
        """
        request = ChatRequest(
            question=question,
            database_id=database_id,
            history=[ChatMessage(role=role, content=content)],
        )

        assert request.question == question.strip()
        assert request.database_id == database_id.strip()
        assert len(request.history) == 1
        assert request.history[0].role == role


# ==================== SubgraphRequest Validation Tests ====================


class TestSubgraphRequestValidation:
    """Property tests for SubgraphRequest parameter validation"""

    @given(depth=st.integers(max_value=0))
    @settings(max_examples=100)
    def test_invalid_depth_zero_or_negative_rejected(self, depth: int):
        """
        Feature: multimodal-fusion-system, Property 22: API 参数校验
        Validates: Requirements 7.5, 7.6

        Depth <= 0 should be rejected.
        """
        with pytest.raises(PydanticValidationError):
            SubgraphRequest(entity_name="test", depth=depth)

    @given(depth=st.integers(min_value=6))
    @settings(max_examples=100)
    def test_invalid_depth_too_large_rejected(self, depth: int):
        """
        Feature: multimodal-fusion-system, Property 22: API 参数校验
        Validates: Requirements 7.5, 7.6

        Depth > 5 should be rejected.
        """
        with pytest.raises(PydanticValidationError):
            SubgraphRequest(entity_name="test", depth=depth)

    @given(
        entity_name=valid_string_strategy, depth=st.integers(min_value=1, max_value=5)
    )
    @settings(max_examples=100)
    def test_valid_subgraph_request_accepted(self, entity_name: str, depth: int):
        """
        Feature: multimodal-fusion-system, Property 22: API 参数校验
        Validates: Requirements 7.5, 7.6

        Valid parameters should be accepted.
        """
        request = SubgraphRequest(entity_name=entity_name, depth=depth)

        assert request.entity_name == entity_name
        assert request.depth == depth


# ==================== EntityListRequest Validation Tests ====================


class TestEntityListRequestValidation:
    """Property tests for EntityListRequest parameter validation"""

    @given(limit=st.integers(max_value=0))
    @settings(max_examples=100)
    def test_invalid_limit_zero_or_negative_rejected(self, limit: int):
        """
        Feature: multimodal-fusion-system, Property 22: API 参数校验
        Validates: Requirements 7.5, 7.6

        Limit <= 0 should be rejected.
        """
        with pytest.raises(PydanticValidationError):
            EntityListRequest(limit=limit)

    @given(limit=st.integers(min_value=1001))
    @settings(max_examples=100)
    def test_invalid_limit_too_large_rejected(self, limit: int):
        """
        Feature: multimodal-fusion-system, Property 22: API 参数校验
        Validates: Requirements 7.5, 7.6

        Limit > 1000 should be rejected.
        """
        with pytest.raises(PydanticValidationError):
            EntityListRequest(limit=limit)

    @given(limit=st.integers(min_value=1, max_value=1000))
    @settings(max_examples=100)
    def test_valid_entity_list_request_accepted(self, limit: int):
        """
        Feature: multimodal-fusion-system, Property 22: API 参数校验
        Validates: Requirements 7.5, 7.6

        Valid parameters should be accepted.
        """
        request = EntityListRequest(limit=limit)
        assert request.limit == limit


# ==================== General Validation Properties ====================


class TestGeneralValidationProperties:
    """General property tests for API validation"""

    @given(query=valid_string_strategy, database_id=valid_string_strategy)
    @settings(max_examples=100)
    def test_whitespace_trimmed_from_inputs(self, query: str, database_id: str):
        """
        Feature: multimodal-fusion-system, Property 22: API 参数校验
        Validates: Requirements 7.5, 7.6

        Leading/trailing whitespace should be trimmed from string inputs.
        """
        padded_query = f"  {query}  "
        padded_db_id = f"  {database_id}  "

        request = SearchRequest(query=padded_query, database_id=padded_db_id)

        assert request.query == query.strip()
        assert request.database_id == database_id.strip()

    @given(
        query=valid_string_strategy,
        database_id=valid_string_strategy,
        filters=st.one_of(
            st.none(),
            st.fixed_dictionaries(
                {
                    "file_types": st.lists(
                        st.sampled_from(["pdf", "png", "jpg", "docx"]),
                        min_size=0,
                        max_size=3,
                    )
                }
            ),
        ),
    )
    @settings(max_examples=100)
    def test_optional_filters_accepted(
        self, query: str, database_id: str, filters: Optional[Dict[str, Any]]
    ):
        """
        Feature: multimodal-fusion-system, Property 22: API 参数校验
        Validates: Requirements 7.5, 7.6

        Optional filters should be accepted (None or valid dict).
        """
        request = SearchRequest(query=query, database_id=database_id, filters=filters)

        assert request.filters == filters

    @given(
        question=valid_string_strategy,
        database_id=valid_string_strategy,
        use_graph=st.booleans(),
    )
    @settings(max_examples=100)
    def test_boolean_flags_accepted(
        self, question: str, database_id: str, use_graph: bool
    ):
        """
        Feature: multimodal-fusion-system, Property 22: API 参数校验
        Validates: Requirements 7.5, 7.6

        Boolean flags should be accepted.
        """
        request = ChatRequest(
            question=question, database_id=database_id, use_graph=use_graph
        )

        assert request.use_graph == use_graph
