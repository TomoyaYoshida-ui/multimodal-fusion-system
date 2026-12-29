"""
Search Service Package - 跨模态检索服务
"""

from .cross_modal import (
    CrossModalResult,
    CrossModalSearchError,
    CrossModalSearchService,
    get_cross_modal_search_service,
)
from .filters import (
    CompositeFilter,
    DatabaseFilter,
    DateRangeFilter,
    FileIdFilter,
    FileTypeFilter,
    FilterBuilder,
    FilterInterface,
    ScoreThresholdFilter,
    SearchResultData,
    apply_filters,
    build_chroma_where,
)
from .reranker import (
    BGEReranker,
    RerankerError,
    RerankerInterface,
    SimpleReranker,
    get_default_reranker,
    get_reranker,
)
from .search_service import (
    SearchError,
    SearchFilter,
    SearchResult,
    SearchService,
    get_search_service,
)

__all__ = [
    # Search Service
    "SearchService",
    "SearchResult",
    "SearchFilter",
    "SearchError",
    "get_search_service",
    # Reranker
    "BGEReranker",
    "SimpleReranker",
    "RerankerInterface",
    "RerankerError",
    "get_reranker",
    "get_default_reranker",
    # Filters
    "FilterInterface",
    "FileTypeFilter",
    "DateRangeFilter",
    "DatabaseFilter",
    "FileIdFilter",
    "ScoreThresholdFilter",
    "CompositeFilter",
    "FilterBuilder",
    "SearchResultData",
    "apply_filters",
    "build_chroma_where",
    # Cross-Modal Search
    "CrossModalSearchService",
    "CrossModalResult",
    "CrossModalSearchError",
    "get_cross_modal_search_service",
]
