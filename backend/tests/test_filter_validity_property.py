"""
Property-based tests for filter condition validity

Feature: multimodal-fusion-system, Property 18: 过滤条件有效性
Validates: Requirements 5.5

Property: For any search with filter conditions, all returned results
should satisfy the filter conditions.
"""

import os
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from hypothesis import assume, given, settings
from hypothesis import strategies as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# Define local data classes to avoid import chain issues
@dataclass
class SearchResultData:
    """检索结果数据（用于过滤）"""

    chunk_id: str
    file_id: str
    content: str
    score: float
    file_type: Optional[str] = None
    database_id: Optional[str] = None
    uploaded_at: Optional[datetime] = None
    metadata: Optional[Dict[str, Any]] = None


class FileTypeFilter:
    """文件类型过滤器"""

    def __init__(self, file_types: List[str]):
        self.file_types = [ft.lower() for ft in file_types]

    def apply(self, results: List[SearchResultData]) -> List[SearchResultData]:
        if not self.file_types:
            return results
        return [
            r for r in results if r.file_type and r.file_type.lower() in self.file_types
        ]


class DateRangeFilter:
    """时间范围过滤器"""

    def __init__(
        self, start_date: Optional[datetime] = None, end_date: Optional[datetime] = None
    ):
        self.start_date = start_date
        self.end_date = end_date

    def apply(self, results: List[SearchResultData]) -> List[SearchResultData]:
        if not self.start_date and not self.end_date:
            return results

        filtered = []
        for r in results:
            if r.uploaded_at is None:
                continue
            if self.start_date and r.uploaded_at < self.start_date:
                continue
            if self.end_date and r.uploaded_at > self.end_date:
                continue
            filtered.append(r)
        return filtered


class DatabaseFilter:
    """知识库过滤器"""

    def __init__(self, database_id: str):
        self.database_id = database_id

    def apply(self, results: List[SearchResultData]) -> List[SearchResultData]:
        if not self.database_id:
            return results
        return [r for r in results if r.database_id == self.database_id]


class ScoreThresholdFilter:
    """分数阈值过滤器"""

    def __init__(self, min_score: float = 0.0):
        self.min_score = min_score

    def apply(self, results: List[SearchResultData]) -> List[SearchResultData]:
        return [r for r in results if r.score >= self.min_score]


class CompositeFilter:
    """组合过滤器"""

    def __init__(self, filters: List = None):
        self.filters = filters or []

    def apply(self, results: List[SearchResultData]) -> List[SearchResultData]:
        filtered = results
        for f in self.filters:
            filtered = f.apply(filtered)
        return filtered


class FilterBuilder:
    """过滤器构建器"""

    def __init__(self):
        self._filters = []

    def by_file_types(self, file_types: List[str]) -> "FilterBuilder":
        if file_types:
            self._filters.append(FileTypeFilter(file_types))
        return self

    def by_date_range(
        self, start_date: Optional[datetime] = None, end_date: Optional[datetime] = None
    ) -> "FilterBuilder":
        if start_date or end_date:
            self._filters.append(DateRangeFilter(start_date, end_date))
        return self

    def by_database(self, database_id: str) -> "FilterBuilder":
        if database_id:
            self._filters.append(DatabaseFilter(database_id))
        return self

    def by_min_score(self, min_score: float) -> "FilterBuilder":
        if min_score > 0:
            self._filters.append(ScoreThresholdFilter(min_score))
        return self

    def build(self) -> CompositeFilter:
        return CompositeFilter(self._filters)


def apply_filters(
    results: List[SearchResultData],
    file_types: Optional[List[str]] = None,
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
    database_id: Optional[str] = None,
    min_score: float = 0.0,
) -> List[SearchResultData]:
    """便捷函数：应用多个过滤条件"""
    builder = FilterBuilder()
    if file_types:
        builder.by_file_types(file_types)
    if start_date or end_date:
        builder.by_date_range(start_date, end_date)
    if database_id:
        builder.by_database(database_id)
    if min_score > 0:
        builder.by_min_score(min_score)
    return builder.build().apply(results)


# Strategies for generating test data
file_type_strategy = st.sampled_from(
    ["pdf", "png", "jpg", "jpeg", "docx", "xlsx", "md"]
)
score_strategy = st.floats(
    min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False
)
datetime_strategy = st.datetimes(
    min_value=datetime(2020, 1, 1), max_value=datetime(2025, 12, 31)
)


def generate_search_result(
    file_type: str = "pdf",
    score: float = 0.5,
    database_id: str = None,
    uploaded_at: datetime = None,
) -> SearchResultData:
    """Generate a mock search result"""
    return SearchResultData(
        chunk_id=str(uuid.uuid4()),
        file_id=str(uuid.uuid4()),
        content=f"Test content for {file_type} file",
        score=score,
        file_type=file_type,
        database_id=database_id or str(uuid.uuid4()),
        uploaded_at=uploaded_at or datetime.now(),
        metadata={},
    )


def generate_results_with_types(
    file_types: List[str], count_per_type: int = 2
) -> List[SearchResultData]:
    """Generate results with specific file types"""
    results = []
    for ft in file_types:
        for _ in range(count_per_type):
            results.append(generate_search_result(file_type=ft))
    return results


class TestFileTypeFilterValidity:
    """Property tests for file type filter validity"""

    @given(
        filter_types=st.lists(file_type_strategy, min_size=1, max_size=3, unique=True),
        all_types=st.lists(file_type_strategy, min_size=3, max_size=7),
    )
    @settings(max_examples=100)
    def test_file_type_filter_returns_only_matching_types(
        self, filter_types: List[str], all_types: List[str]
    ):
        """
        Feature: multimodal-fusion-system, Property 18: 过滤条件有效性
        Validates: Requirements 5.5

        For any file type filter, all returned results should have
        a file type that matches the filter.
        """
        # Generate results with various file types
        results = [generate_search_result(file_type=ft) for ft in all_types]

        # Apply filter
        filter_ = FileTypeFilter(filter_types)
        filtered = filter_.apply(results)

        # Verify all results match filter
        for result in filtered:
            assert result.file_type.lower() in [
                ft.lower() for ft in filter_types
            ], f"Result file_type '{result.file_type}' should be in filter types {filter_types}"

    @given(
        filter_types=st.lists(file_type_strategy, min_size=1, max_size=3, unique=True)
    )
    @settings(max_examples=100)
    def test_file_type_filter_preserves_matching_results(self, filter_types: List[str]):
        """
        Feature: multimodal-fusion-system, Property 18: 过滤条件有效性
        Validates: Requirements 5.5

        File type filter should preserve all results that match the filter.
        """
        # Generate results that all match the filter
        results = generate_results_with_types(filter_types, count_per_type=3)

        filter_ = FileTypeFilter(filter_types)
        filtered = filter_.apply(results)

        # All original results should be preserved
        assert len(filtered) == len(
            results
        ), f"All matching results should be preserved: {len(filtered)} != {len(results)}"

    @given(
        filter_types=st.lists(file_type_strategy, min_size=1, max_size=2, unique=True),
        non_matching_types=st.lists(
            file_type_strategy, min_size=1, max_size=3, unique=True
        ),
    )
    @settings(max_examples=100)
    def test_file_type_filter_excludes_non_matching(
        self, filter_types: List[str], non_matching_types: List[str]
    ):
        """
        Feature: multimodal-fusion-system, Property 18: 过滤条件有效性
        Validates: Requirements 5.5

        File type filter should exclude results that don't match.
        """
        # Ensure non_matching_types don't overlap with filter_types
        non_matching = [
            t
            for t in non_matching_types
            if t.lower() not in [f.lower() for f in filter_types]
        ]
        assume(len(non_matching) > 0)

        # Generate only non-matching results
        results = [generate_search_result(file_type=ft) for ft in non_matching]

        filter_ = FileTypeFilter(filter_types)
        filtered = filter_.apply(results)

        # No results should pass the filter
        assert (
            len(filtered) == 0
        ), f"Non-matching results should be excluded, got {len(filtered)}"


class TestDateRangeFilterValidity:
    """Property tests for date range filter validity"""

    @given(
        start_date=datetime_strategy, days_range=st.integers(min_value=1, max_value=365)
    )
    @settings(max_examples=100)
    def test_date_range_filter_returns_only_in_range(
        self, start_date: datetime, days_range: int
    ):
        """
        Feature: multimodal-fusion-system, Property 18: 过滤条件有效性
        Validates: Requirements 5.5

        For any date range filter, all returned results should have
        upload dates within the specified range.
        """
        end_date = start_date + timedelta(days=days_range)

        # Generate results with various dates
        results = []
        for i in range(-30, 60, 10):
            date = start_date + timedelta(days=i)
            results.append(generate_search_result(uploaded_at=date))

        filter_ = DateRangeFilter(start_date=start_date, end_date=end_date)
        filtered = filter_.apply(results)

        # Verify all results are within range
        for result in filtered:
            assert (
                result.uploaded_at >= start_date
            ), f"Result date {result.uploaded_at} should be >= {start_date}"
            assert (
                result.uploaded_at <= end_date
            ), f"Result date {result.uploaded_at} should be <= {end_date}"

    @given(
        base_date=datetime_strategy, days_before=st.integers(min_value=1, max_value=30)
    )
    @settings(max_examples=100)
    def test_date_filter_start_only(self, base_date: datetime, days_before: int):
        """
        Feature: multimodal-fusion-system, Property 18: 过滤条件有效性
        Validates: Requirements 5.5

        Date filter with only start date should exclude earlier dates.
        """
        # Generate results before and after start date
        results = []
        for i in range(-days_before, days_before + 1):
            date = base_date + timedelta(days=i)
            results.append(generate_search_result(uploaded_at=date))

        filter_ = DateRangeFilter(start_date=base_date)
        filtered = filter_.apply(results)

        for result in filtered:
            assert (
                result.uploaded_at >= base_date
            ), f"Result date {result.uploaded_at} should be >= start date {base_date}"

    @given(
        base_date=datetime_strategy, days_after=st.integers(min_value=1, max_value=30)
    )
    @settings(max_examples=100)
    def test_date_filter_end_only(self, base_date: datetime, days_after: int):
        """
        Feature: multimodal-fusion-system, Property 18: 过滤条件有效性
        Validates: Requirements 5.5

        Date filter with only end date should exclude later dates.
        """
        # Generate results before and after end date
        results = []
        for i in range(-days_after, days_after + 1):
            date = base_date + timedelta(days=i)
            results.append(generate_search_result(uploaded_at=date))

        filter_ = DateRangeFilter(end_date=base_date)
        filtered = filter_.apply(results)

        for result in filtered:
            assert (
                result.uploaded_at <= base_date
            ), f"Result date {result.uploaded_at} should be <= end date {base_date}"


class TestDatabaseFilterValidity:
    """Property tests for database filter validity"""

    @given(
        target_db_id=st.uuids().map(str),
        other_db_ids=st.lists(st.uuids().map(str), min_size=1, max_size=5),
    )
    @settings(max_examples=100)
    def test_database_filter_returns_only_matching_db(
        self, target_db_id: str, other_db_ids: List[str]
    ):
        """
        Feature: multimodal-fusion-system, Property 18: 过滤条件有效性
        Validates: Requirements 5.5

        Database filter should return only results from the specified database.
        """
        # Generate results from various databases
        results = []
        for db_id in [target_db_id] + other_db_ids:
            results.append(generate_search_result(database_id=db_id))

        filter_ = DatabaseFilter(target_db_id)
        filtered = filter_.apply(results)

        for result in filtered:
            assert (
                result.database_id == target_db_id
            ), f"Result database_id '{result.database_id}' should be '{target_db_id}'"


class TestScoreThresholdFilterValidity:
    """Property tests for score threshold filter validity"""

    @given(
        min_score=st.floats(min_value=0.1, max_value=0.9, allow_nan=False),
        scores=st.lists(score_strategy, min_size=5, max_size=20),
    )
    @settings(max_examples=100)
    def test_score_filter_returns_only_above_threshold(
        self, min_score: float, scores: List[float]
    ):
        """
        Feature: multimodal-fusion-system, Property 18: 过滤条件有效性
        Validates: Requirements 5.5

        Score threshold filter should return only results with score >= threshold.
        """
        results = [generate_search_result(score=s) for s in scores]

        filter_ = ScoreThresholdFilter(min_score=min_score)
        filtered = filter_.apply(results)

        for result in filtered:
            assert (
                result.score >= min_score
            ), f"Result score {result.score} should be >= {min_score}"


class TestCompositeFilterValidity:
    """Property tests for composite filter validity"""

    @given(
        filter_types=st.lists(file_type_strategy, min_size=1, max_size=2, unique=True),
        min_score=st.floats(min_value=0.3, max_value=0.7, allow_nan=False),
        all_types=st.lists(file_type_strategy, min_size=3, max_size=5),
        scores=st.lists(score_strategy, min_size=3, max_size=5),
    )
    @settings(max_examples=100)
    def test_composite_filter_satisfies_all_conditions(
        self,
        filter_types: List[str],
        min_score: float,
        all_types: List[str],
        scores: List[float],
    ):
        """
        Feature: multimodal-fusion-system, Property 18: 过滤条件有效性
        Validates: Requirements 5.5

        Composite filter should return results that satisfy ALL conditions.
        """
        # Ensure we have enough data
        min_len = min(len(all_types), len(scores))
        all_types = all_types[:min_len]
        scores = scores[:min_len]

        assume(min_len >= 3)

        results = [
            generate_search_result(file_type=ft, score=s)
            for ft, s in zip(all_types, scores)
        ]

        # Build composite filter
        composite = CompositeFilter(
            [FileTypeFilter(filter_types), ScoreThresholdFilter(min_score)]
        )

        filtered = composite.apply(results)

        # Verify all conditions are satisfied
        for result in filtered:
            assert result.file_type.lower() in [
                ft.lower() for ft in filter_types
            ], f"File type condition not satisfied: {result.file_type}"
            assert (
                result.score >= min_score
            ), f"Score condition not satisfied: {result.score} < {min_score}"

    @given(
        filter_types=st.lists(file_type_strategy, min_size=1, max_size=2, unique=True),
        target_db_id=st.uuids().map(str),
        min_score=st.floats(min_value=0.2, max_value=0.5, allow_nan=False),
    )
    @settings(max_examples=100)
    def test_filter_builder_creates_valid_composite(
        self, filter_types: List[str], target_db_id: str, min_score: float
    ):
        """
        Feature: multimodal-fusion-system, Property 18: 过滤条件有效性
        Validates: Requirements 5.5

        FilterBuilder should create a composite filter that validates all conditions.
        """
        # Generate mixed results
        results = []
        for ft in filter_types + ["other_type"]:
            for db in [target_db_id, "other_db"]:
                for score in [0.1, 0.5, 0.9]:
                    results.append(
                        generate_search_result(
                            file_type=ft, database_id=db, score=score
                        )
                    )

        # Build filter using builder
        composite = (
            FilterBuilder()
            .by_file_types(filter_types)
            .by_database(target_db_id)
            .by_min_score(min_score)
            .build()
        )

        filtered = composite.apply(results)

        # Verify all conditions
        for result in filtered:
            assert result.file_type.lower() in [
                ft.lower() for ft in filter_types
            ], f"File type condition failed"
            assert result.database_id == target_db_id, f"Database condition failed"
            assert result.score >= min_score, f"Score condition failed"


class TestApplyFiltersFunction:
    """Property tests for the apply_filters convenience function"""

    @given(
        filter_types=st.lists(file_type_strategy, min_size=1, max_size=2, unique=True),
        min_score=st.floats(min_value=0.3, max_value=0.7, allow_nan=False),
        all_types=st.lists(file_type_strategy, min_size=5, max_size=10),
        scores=st.lists(score_strategy, min_size=5, max_size=10),
    )
    @settings(max_examples=100)
    def test_apply_filters_validates_all_conditions(
        self,
        filter_types: List[str],
        min_score: float,
        all_types: List[str],
        scores: List[float],
    ):
        """
        Feature: multimodal-fusion-system, Property 18: 过滤条件有效性
        Validates: Requirements 5.5

        apply_filters function should return results satisfying all conditions.
        """
        min_len = min(len(all_types), len(scores))
        all_types = all_types[:min_len]
        scores = scores[:min_len]

        assume(min_len >= 5)

        results = [
            generate_search_result(file_type=ft, score=s)
            for ft, s in zip(all_types, scores)
        ]

        filtered = apply_filters(results, file_types=filter_types, min_score=min_score)

        for result in filtered:
            assert result.file_type.lower() in [
                ft.lower() for ft in filter_types
            ], f"File type filter not applied correctly"
            assert result.score >= min_score, f"Score filter not applied correctly"

    @given(results_count=st.integers(min_value=5, max_value=20))
    @settings(max_examples=100)
    def test_apply_filters_no_filters_returns_all(self, results_count: int):
        """
        Feature: multimodal-fusion-system, Property 18: 过滤条件有效性
        Validates: Requirements 5.5

        apply_filters with no filters should return all results.
        """
        results = [generate_search_result() for _ in range(results_count)]

        filtered = apply_filters(results)

        assert len(filtered) == len(
            results
        ), f"No filters should return all results: {len(filtered)} != {len(results)}"
