"""
语义检索 API 路由

实现语义检索接口

Requirements: 7.2
"""

from datetime import datetime
import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from api.exceptions import ValidationError
from api.models import SearchRequest, SearchResponse, SearchResultItem
from models.database import get_db
from models.schemas import File as FileModel
from services.search.search_service import (
    SearchFilter,
    SearchResult,
    SearchService,
    get_search_service,
)

router = APIRouter()
logger = logging.getLogger(__name__)


def get_search_service_dep() -> SearchService:
    """获取检索服务实例"""
    return get_search_service()


def _sort_results_by_time(results: List[SearchResult]) -> List[SearchResult]:
    """
    Sort search results by file_id and start_time for temporal content.
    Results from the same file are ordered chronologically.
    Non-temporal results maintain their original order.

    Requirements: 3.3
    """
    if not results:
        return results

    unique_file_ids = {r.file_id for r in results if r.file_id}
    if len(unique_file_ids) <= 1:
        return results

    grouped: Dict[str, List[SearchResult]] = {}
    group_order: List[str] = []
    non_temporal_results: List[SearchResult] = []

    for r in results:
        if r.start_time is None:
            non_temporal_results.append(r)
            continue
        file_key = r.file_id or "__unknown__"
        if file_key not in grouped:
            grouped[file_key] = []
            group_order.append(file_key)
        grouped[file_key].append(r)

    sorted_results: List[SearchResult] = []
    for file_key in group_order:
        group = grouped[file_key]
        group.sort(key=lambda x: x.start_time or 0)
        sorted_results.extend(group)

    sorted_results.extend(non_temporal_results)
    return sorted_results


@router.post(
    "",
    response_model=SearchResponse,
    summary="语义检索",
    description="基于语义向量的相似性检索",
)
async def semantic_search(
    request: SearchRequest,
    search_service: SearchService = Depends(get_search_service_dep),
    db: AsyncSession = Depends(get_db),
):
    """
    语义检索

    - 将查询文本转化为语义向量
    - 在 ChromaDB 中执行相似性搜索
    - 使用 Reranker 进行精细排序
    - 支持按文件类型、时间范围过滤
    """
    # 构建过滤条件
    filters = None
    if request.filters:
        filters = SearchFilter(
            file_types=request.filters.get("file_types"),
            date_start=request.filters.get("date_start"),
            date_end=request.filters.get("date_end"),
            file_ids=request.filters.get("file_ids"),
        )

    # 执行检索
    initial_top_k = min(max(request.top_k * 2, request.top_k), 24)
    results = await search_service.search_with_rerank(
        query=request.query,
        database_id=request.database_id,
        top_k=request.top_k,
        initial_top_k=initial_top_k,
        filters=filters,
    )
    runtime_info = search_service.embedding_service.get_runtime_info()
    logger.warning(
        "SEARCH_RUNTIME query=%s top_k=%s result_count=%s model=%s model_type=%s cache_hit=%s cache_enabled=%s offline=%s",
        request.query.strip(),
        request.top_k,
        len(results),
        runtime_info.get("model_name"),
        runtime_info.get("model_type"),
        runtime_info.get("cache_hit"),
        runtime_info.get("cache_enabled"),
        runtime_info.get("offline_mode"),
    )
    print(
        "SEARCH_RUNTIME",
        {
            "query": request.query.strip(),
            "top_k": request.top_k,
            "result_count": len(results),
            "model": runtime_info.get("model_name"),
            "model_type": runtime_info.get("model_type"),
            "cache_hit": runtime_info.get("cache_hit"),
            "cache_enabled": runtime_info.get("cache_enabled"),
            "offline": runtime_info.get("offline_mode"),
        },
    )

    # Sort results by file_id and start_time for temporal content
    # This ensures results from the same file are ordered chronologically
    results = _sort_results_by_time(results)

    file_ids = {r.file_id for r in results if r.file_id}
    file_map: Dict[str, Dict[str, Any]] = {}
    if file_ids:
        rows = (
            await db.execute(
                select(
                    FileModel.file_id, FileModel.filename, FileModel.file_type
                ).where(FileModel.file_id.in_(file_ids))
            )
        ).all()
        file_map = {fid: {"filename": fn, "file_type": ft} for (fid, fn, ft) in rows}

    # 转换结果格式
    result_items = []
    for r in results:
        meta = file_map.get(r.file_id, {})
        filename = meta.get("filename") or (
            r.file_metadata.filename if r.file_metadata else ""
        )
        file_type = meta.get("file_type") or (
            r.file_metadata.file_type if r.file_metadata else ""
        )

        # Format timestamp range if available
        formatted_time_range = None
        if r.start_time is not None and r.end_time is not None:
            from utils.timestamp_utils import TimestampFormatter

            start_ms = TimestampFormatter.seconds_to_milliseconds(r.start_time)
            end_ms = TimestampFormatter.seconds_to_milliseconds(r.end_time)
            formatted_time_range = TimestampFormatter.format_time_range(
                start_ms, end_ms
            )

        result_items.append(
            SearchResultItem(
                chunk_id=r.chunk_id,
                file_id=r.file_id,
                content=r.content,
                score=r.score,
                metadata=r.metadata.to_dict() if r.metadata else None,
                file_metadata={
                    "file_id": r.file_id,
                    "filename": filename,
                    "file_type": file_type,
                },
                modality=r.modality,
                start_time=r.start_time,
                end_time=r.end_time,
                formatted_time_range=formatted_time_range,
            )
        )

    return SearchResponse(
        results=result_items, total=len(result_items), query=request.query
    )


@router.post(
    "/images",
    response_model=SearchResponse,
    summary="以文搜图",
    description="使用文本查询检索图片",
)
async def search_images(
    request: SearchRequest,
    search_service: SearchService = Depends(get_search_service_dep),
    db: AsyncSession = Depends(get_db),
):
    """以文搜图：使用文本查询检索图片"""
    results = await search_service.search_images(
        query=request.query, database_id=request.database_id, top_k=request.top_k
    )

    file_ids = {r.file_id for r in results if r.file_id}
    file_map: Dict[str, Dict[str, Any]] = {}
    if file_ids:
        rows = (
            await db.execute(
                select(
                    FileModel.file_id, FileModel.filename, FileModel.file_type
                ).where(FileModel.file_id.in_(file_ids))
            )
        ).all()
        file_map = {fid: {"filename": fn, "file_type": ft} for (fid, fn, ft) in rows}

    result_items = []
    for r in results:
        meta = file_map.get(r.file_id, {})
        filename = meta.get("filename") or (
            r.file_metadata.filename if r.file_metadata else ""
        )
        file_type = meta.get("file_type") or (
            r.file_metadata.file_type if r.file_metadata else ""
        )
        result_items.append(
            SearchResultItem(
                chunk_id=r.chunk_id,
                file_id=r.file_id,
                content=r.content,
                score=r.score,
                metadata=r.metadata.to_dict() if r.metadata else None,
                file_metadata={
                    "file_id": r.file_id,
                    "filename": filename,
                    "file_type": file_type,
                },
            )
        )

    return SearchResponse(
        results=result_items, total=len(result_items), query=request.query
    )
