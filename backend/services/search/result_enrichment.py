"""
检索结果 enrichment：校验 file_id 在 MySQL 中存在，并补全 filename。

性能优化：
- 批量查询（已实现）
- LRU 内存缓存（新增）
- 查询性能监控（新增）
"""

import time
from typing import Dict, List, Set

from sqlalchemy import select

from models.database import AsyncSessionLocal
from models.schemas import File as FileModel
from services.search.search_service import FileMetadata, SearchResult
from services.monitoring import LRUCache, get_db_perf_monitor

_file_metadata_cache = LRUCache(max_size=2000, ttl_seconds=300, cache_name="file_metadata")


async def load_file_map(file_ids: Set[str]) -> Dict[str, Dict[str, str]]:
    """
    批量加载文件元数据

    优化：
    - 使用缓存避免重复查询
    - 批量查询避免N+1问题
    - 性能监控
    """
    if not file_ids:
        return {}

    monitor = get_db_perf_monitor()
    result: Dict[str, Dict[str, str]] = {}
    uncached_ids: Set[str] = set()

    for fid in file_ids:
        cached = _file_metadata_cache.get(fid)
        if cached is not None:
            result[fid] = cached
        else:
            uncached_ids.add(fid)

    if not uncached_ids:
        return result

    start_time = time.time()
    is_error = False
    try:
        async with AsyncSessionLocal() as db:
            rows = (
                await db.execute(
                    select(
                        FileModel.file_id,
                        FileModel.filename,
                        FileModel.file_type,
                    ).where(FileModel.file_id.in_(uncached_ids))
                )
            ).all()

        for fid, fn, ft in rows:
            meta = {"filename": fn or "", "file_type": ft or ""}
            result[fid] = meta
            _file_metadata_cache.set(fid, meta)

        return result
    except Exception:
        is_error = True
        raise
    finally:
        duration_ms = (time.time() - start_time) * 1000
        monitor.record_query(
            "file_metadata",
            duration_ms,
            f"load_file_map: {len(uncached_ids)} ids",
            is_error,
        )


async def filter_and_enrich_search_results(
    results: List[SearchResult],
) -> List[SearchResult]:
    """丢弃 MySQL 中不存在的 file_id，并补全文件名。"""
    if not results:
        return []

    file_ids = {r.file_id for r in results if r.file_id}
    file_map = await load_file_map(file_ids)

    enriched: List[SearchResult] = []
    for result in results:
        meta = file_map.get(result.file_id)
        if not meta:
            continue

        result.file_metadata = FileMetadata(
            file_id=result.file_id,
            filename=meta["filename"],
            file_type=meta["file_type"],
        )
        enriched.append(result)

    return enriched


def invalidate_file_metadata_cache(file_id: str = None):
    """
    使文件元数据缓存失效

    Args:
        file_id: 文件ID，如果为None则清空所有缓存
    """
    if file_id:
        _file_metadata_cache.invalidate(file_id)
    else:
        _file_metadata_cache.clear()


def get_file_metadata_cache_stats() -> Dict[str, any]:
    """获取文件元数据缓存统计"""
    return _file_metadata_cache.get_stats()
