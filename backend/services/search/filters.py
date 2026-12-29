"""
Search Filters - 检索结果过滤模块

实现按文件类型、时间范围等条件过滤检索结果

Requirements: 5.5
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional


class FilterError(Exception):
    """过滤相关错误"""

    pass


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


class FilterInterface(ABC):
    """过滤器接口"""

    @abstractmethod
    def apply(self, results: List[SearchResultData]) -> List[SearchResultData]:
        """应用过滤"""
        pass

    @abstractmethod
    def to_chroma_where(self) -> Optional[Dict[str, Any]]:
        """转换为 ChromaDB where 子句（如果支持）"""
        pass


class FileTypeFilter(FilterInterface):
    """
    文件类型过滤器

    按文件类型过滤检索结果

    Requirements: 5.5
    """

    def __init__(self, file_types: List[str]):
        """
        初始化文件类型过滤器

        Args:
            file_types: 允许的文件类型列表
        """
        self.file_types = [ft.lower() for ft in file_types]

    def apply(self, results: List[SearchResultData]) -> List[SearchResultData]:
        """
        应用文件类型过滤

        Args:
            results: 检索结果列表

        Returns:
            过滤后的结果
        """
        if not self.file_types:
            return results

        return [
            r for r in results if r.file_type and r.file_type.lower() in self.file_types
        ]

    def to_chroma_where(self) -> Optional[Dict[str, Any]]:
        """转换为 ChromaDB where 子句"""
        if not self.file_types:
            return None

        if len(self.file_types) == 1:
            return {"file_type": self.file_types[0]}
        else:
            return {"file_type": {"$in": self.file_types}}


class DateRangeFilter(FilterInterface):
    """
    时间范围过滤器

    按上传时间过滤检索结果

    Requirements: 5.5
    """

    def __init__(
        self, start_date: Optional[datetime] = None, end_date: Optional[datetime] = None
    ):
        """
        初始化时间范围过滤器

        Args:
            start_date: 开始时间（包含）
            end_date: 结束时间（包含）
        """
        self.start_date = start_date
        self.end_date = end_date

    def apply(self, results: List[SearchResultData]) -> List[SearchResultData]:
        """
        应用时间范围过滤

        Args:
            results: 检索结果列表

        Returns:
            过滤后的结果
        """
        if not self.start_date and not self.end_date:
            return results

        filtered = []
        for r in results:
            if r.uploaded_at is None:
                # 没有时间信息的结果，根据策略决定是否保留
                continue

            if self.start_date and r.uploaded_at < self.start_date:
                continue

            if self.end_date and r.uploaded_at > self.end_date:
                continue

            filtered.append(r)

        return filtered

    def to_chroma_where(self) -> Optional[Dict[str, Any]]:
        """
        ChromaDB 不直接支持日期过滤，返回 None
        需要在后处理中应用
        """
        return None


class DatabaseFilter(FilterInterface):
    """
    知识库过滤器

    按知识库ID过滤检索结果
    """

    def __init__(self, database_id: str):
        """
        初始化知识库过滤器

        Args:
            database_id: 知识库ID
        """
        self.database_id = database_id

    def apply(self, results: List[SearchResultData]) -> List[SearchResultData]:
        """应用知识库过滤"""
        if not self.database_id:
            return results

        return [r for r in results if r.database_id == self.database_id]

    def to_chroma_where(self) -> Optional[Dict[str, Any]]:
        """转换为 ChromaDB where 子句"""
        if not self.database_id:
            return None
        return {"database_id": self.database_id}


class FileIdFilter(FilterInterface):
    """
    文件ID过滤器

    按文件ID过滤检索结果
    """

    def __init__(self, file_ids: List[str]):
        """
        初始化文件ID过滤器

        Args:
            file_ids: 文件ID列表
        """
        self.file_ids = set(file_ids)

    def apply(self, results: List[SearchResultData]) -> List[SearchResultData]:
        """应用文件ID过滤"""
        if not self.file_ids:
            return results

        return [r for r in results if r.file_id in self.file_ids]

    def to_chroma_where(self) -> Optional[Dict[str, Any]]:
        """转换为 ChromaDB where 子句"""
        if not self.file_ids:
            return None

        file_ids_list = list(self.file_ids)
        if len(file_ids_list) == 1:
            return {"file_id": file_ids_list[0]}
        else:
            return {"file_id": {"$in": file_ids_list}}


class ScoreThresholdFilter(FilterInterface):
    """
    分数阈值过滤器

    过滤低于阈值的结果
    """

    def __init__(self, min_score: float = 0.0):
        """
        初始化分数阈值过滤器

        Args:
            min_score: 最小分数阈值
        """
        self.min_score = min_score

    def apply(self, results: List[SearchResultData]) -> List[SearchResultData]:
        """应用分数阈值过滤"""
        return [r for r in results if r.score >= self.min_score]

    def to_chroma_where(self) -> Optional[Dict[str, Any]]:
        """ChromaDB 不支持分数过滤，返回 None"""
        return None


class CompositeFilter(FilterInterface):
    """
    组合过滤器

    组合多个过滤器，按顺序应用
    """

    def __init__(self, filters: List[FilterInterface] = None):
        """
        初始化组合过滤器

        Args:
            filters: 过滤器列表
        """
        self.filters = filters or []

    def add_filter(self, filter_: FilterInterface) -> "CompositeFilter":
        """添加过滤器"""
        self.filters.append(filter_)
        return self

    def apply(self, results: List[SearchResultData]) -> List[SearchResultData]:
        """依次应用所有过滤器"""
        filtered = results
        for f in self.filters:
            filtered = f.apply(filtered)
        return filtered

    def to_chroma_where(self) -> Optional[Dict[str, Any]]:
        """
        合并所有过滤器的 ChromaDB where 子句
        """
        conditions = []
        for f in self.filters:
            where = f.to_chroma_where()
            if where:
                conditions.append(where)

        if not conditions:
            return None
        elif len(conditions) == 1:
            return conditions[0]
        else:
            return {"$and": conditions}


class FilterBuilder:
    """
    过滤器构建器

    提供流式 API 构建过滤器
    """

    def __init__(self):
        self._filters: List[FilterInterface] = []

    def by_file_types(self, file_types: List[str]) -> "FilterBuilder":
        """按文件类型过滤"""
        if file_types:
            self._filters.append(FileTypeFilter(file_types))
        return self

    def by_date_range(
        self, start_date: Optional[datetime] = None, end_date: Optional[datetime] = None
    ) -> "FilterBuilder":
        """按时间范围过滤"""
        if start_date or end_date:
            self._filters.append(DateRangeFilter(start_date, end_date))
        return self

    def by_database(self, database_id: str) -> "FilterBuilder":
        """按知识库过滤"""
        if database_id:
            self._filters.append(DatabaseFilter(database_id))
        return self

    def by_file_ids(self, file_ids: List[str]) -> "FilterBuilder":
        """按文件ID过滤"""
        if file_ids:
            self._filters.append(FileIdFilter(file_ids))
        return self

    def by_min_score(self, min_score: float) -> "FilterBuilder":
        """按最小分数过滤"""
        if min_score > 0:
            self._filters.append(ScoreThresholdFilter(min_score))
        return self

    def build(self) -> CompositeFilter:
        """构建组合过滤器"""
        return CompositeFilter(self._filters)


def apply_filters(
    results: List[SearchResultData],
    file_types: Optional[List[str]] = None,
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
    database_id: Optional[str] = None,
    file_ids: Optional[List[str]] = None,
    min_score: float = 0.0,
) -> List[SearchResultData]:
    """
    便捷函数：应用多个过滤条件

    Args:
        results: 检索结果列表
        file_types: 文件类型列表
        start_date: 开始时间
        end_date: 结束时间
        database_id: 知识库ID
        file_ids: 文件ID列表
        min_score: 最小分数

    Returns:
        过滤后的结果

    Requirements: 5.5
    """
    builder = FilterBuilder()

    if file_types:
        builder.by_file_types(file_types)

    if start_date or end_date:
        builder.by_date_range(start_date, end_date)

    if database_id:
        builder.by_database(database_id)

    if file_ids:
        builder.by_file_ids(file_ids)

    if min_score > 0:
        builder.by_min_score(min_score)

    composite_filter = builder.build()
    return composite_filter.apply(results)


def build_chroma_where(
    database_id: Optional[str] = None,
    file_types: Optional[List[str]] = None,
    file_ids: Optional[List[str]] = None,
) -> Optional[Dict[str, Any]]:
    """
    构建 ChromaDB where 子句

    Args:
        database_id: 知识库ID
        file_types: 文件类型列表
        file_ids: 文件ID列表

    Returns:
        ChromaDB where 子句
    """
    builder = FilterBuilder()

    if database_id:
        builder.by_database(database_id)

    if file_types:
        builder.by_file_types(file_types)

    if file_ids:
        builder.by_file_ids(file_ids)

    return builder.build().to_chroma_where()
