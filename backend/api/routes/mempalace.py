from typing import Any, Dict, List

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from api.models import (
    MemPalaceSearchRequest,
    MemPalaceSearchResponse,
    MemPalaceStatusResponse,
    SearchResultItem,
)
from models.database import get_db
from models.schemas import File as FileModel
from services.mempalace_service import MemPalaceService, get_mempalace_service
from services.search.search_service import (
    SearchFilter,
    SearchResult,
    SearchService,
    get_search_service,
)
from utils.timestamp_utils import TimestampFormatter

router = APIRouter()


def get_search_service_dep() -> SearchService:
    return get_search_service()


def get_mempalace_service_dep() -> MemPalaceService:
    return get_mempalace_service()


def _sort_results_by_time(results: List[SearchResult]) -> List[SearchResult]:
    if not results:
        return results

    unique_file_ids = {r.file_id for r in results if r.file_id}
    if len(unique_file_ids) <= 1:
        return results

    grouped: Dict[str, List[SearchResult]] = {}
    group_order: List[str] = []
    non_temporal_results: List[SearchResult] = []

    for result in results:
        if result.start_time is None:
            non_temporal_results.append(result)
            continue
        file_key = result.file_id or "__unknown__"
        if file_key not in grouped:
            grouped[file_key] = []
            group_order.append(file_key)
        grouped[file_key].append(result)

    sorted_results: List[SearchResult] = []
    for file_key in group_order:
        group = grouped[file_key]
        group.sort(key=lambda value: value.start_time or 0)
        sorted_results.extend(group)

    sorted_results.extend(non_temporal_results)
    return sorted_results


@router.get(
    "/status",
    response_model=MemPalaceStatusResponse,
    summary="MemPalace 状态",
    description="返回 MemPalace 集成可用性状态",
)
async def get_status(
    mempalace_service: MemPalaceService = Depends(get_mempalace_service_dep),
):
    status = mempalace_service.get_status()
    return MemPalaceStatusResponse(
        enabled=status.enabled,
        available=status.available,
        mode=status.mode,
        command=status.command,
        workspace=status.workspace,
        message=status.message,
    )


@router.post(
    "/search",
    response_model=MemPalaceSearchResponse,
    summary="MemPalace 语义检索",
    description="MemPalace 接入检索接口，当前默认代理到现有检索服务",
)
async def mempalace_search(
    request: MemPalaceSearchRequest,
    search_service: SearchService = Depends(get_search_service_dep),
    mempalace_service: MemPalaceService = Depends(get_mempalace_service_dep),
    db: AsyncSession = Depends(get_db),
):
    status = mempalace_service.get_status()
    filters = dict(request.filters) if request.filters else {}
    if request.wing:
        filters["wing"] = request.wing
    if request.room:
        filters["room"] = request.room

    search_filters = (
        SearchFilter(
            file_types=filters.get("file_types"),
            date_start=filters.get("date_start"),
            date_end=filters.get("date_end"),
            file_ids=filters.get("file_ids"),
        )
        if filters
        else None
    )

    initial_top_k = min(max(request.top_k * 2, request.top_k), 24)
    results = await search_service.search_with_rerank(
        query=request.query,
        database_id=request.database_id,
        top_k=request.top_k,
        initial_top_k=initial_top_k,
        filters=search_filters,
    )
    results = _sort_results_by_time(results)

    file_ids = {result.file_id for result in results if result.file_id}
    file_map: Dict[str, Dict[str, Any]] = {}
    if file_ids:
        rows = (
            await db.execute(
                select(FileModel.file_id, FileModel.filename, FileModel.file_type).where(
                    FileModel.file_id.in_(file_ids)
                )
            )
        ).all()
        file_map = {fid: {"filename": fn, "file_type": ft} for (fid, fn, ft) in rows}

    result_items: List[SearchResultItem] = []
    for result in results:
        meta = file_map.get(result.file_id, {})
        filename = meta.get("filename") or (
            result.file_metadata.filename if result.file_metadata else ""
        )
        file_type = meta.get("file_type") or (
            result.file_metadata.file_type if result.file_metadata else ""
        )
        formatted_time_range = None
        if result.start_time is not None and result.end_time is not None:
            start_ms = TimestampFormatter.seconds_to_milliseconds(result.start_time)
            end_ms = TimestampFormatter.seconds_to_milliseconds(result.end_time)
            formatted_time_range = TimestampFormatter.format_time_range(start_ms, end_ms)

        result_items.append(
            SearchResultItem(
                chunk_id=result.chunk_id,
                file_id=result.file_id,
                content=result.content,
                score=result.score,
                metadata=result.metadata.to_dict() if result.metadata else None,
                file_metadata={
                    "file_id": result.file_id,
                    "filename": filename,
                    "file_type": file_type,
                },
                modality=result.modality,
                start_time=result.start_time,
                end_time=result.end_time,
                formatted_time_range=formatted_time_range,
            )
        )

    fallback_used = status.mode != "native" or not status.available
    source = "mempalace" if status.available else "internal"

    return MemPalaceSearchResponse(
        results=result_items,
        total=len(result_items),
        query=request.query,
        source=source,
        mode=status.mode,
        fallback_used=fallback_used,
    )
