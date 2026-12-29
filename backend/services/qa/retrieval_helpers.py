"""问答检索辅助：参考文献意图、论文路由、结果合并、诊断日志。"""

from __future__ import annotations

import re
import sys
from typing import List, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from models.database import AsyncSessionLocal
from models.schemas import File
from services.knowledge.paper_citation_utils import (
    get_academic_query_expansion,
    get_paper_by_key,
    resolve_paper_from_filename,
    resolve_paper_from_query,
)
from services.search.chunk_filters import is_page_only_chunk
from services.search.search_service import SearchResult

_BIBLIOGRAPHY_QUESTION_RE = re.compile(
    r"参考文献|references|bibliography|引用(?:了哪些|文献)|cite|citation",
    re.IGNORECASE,
)
_CITATION_PATH_RE = re.compile(
    r"引用路径|从.+到.+的.*路径|citation\s*path|path\s+from",
    re.IGNORECASE,
)
_CITES_CHECK_RE = re.compile(
    r"是否引用|有没有引用|does\s+.+\s+cite|cite\s+.+\s+paper",
    re.IGNORECASE,
)
_REF_CONTENT_RE = re.compile(r"references|bibliography|参考文献", re.IGNORECASE)


def is_bibliography_question(question: str) -> bool:
    return bool(_BIBLIOGRAPHY_QUESTION_RE.search(question or ""))


def is_citation_path_question(question: str) -> bool:
    return bool(_CITATION_PATH_RE.search(question or ""))


def is_cites_check_question(question: str) -> bool:
    return bool(_CITES_CHECK_RE.search(question or ""))


def extract_citation_path_endpoints(question: str) -> tuple[str, str]:
    q = (question or "").strip()
    m = re.search(
        r"从\s*(.+?)\s*到\s*(.+?)(?:论文)?(?:的引用路径|的引用|路径|是什么|$)",
        q,
    )
    if m:
        from_q = re.sub(r"（[^）]+）\s*$", "", m.group(1).strip())
        to_q = re.sub(r"\s*论文\s*$", "", m.group(2).strip())
        return from_q, to_q
    m = re.search(
        r"from\s+(.+?)\s+to\s+(.+?)(?:\s+paper)?(?:\?|$)",
        q,
        re.IGNORECASE,
    )
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return "", ""


def extract_cites_check_endpoints(question: str) -> tuple[str, str]:
    q = (question or "").strip()
    m = re.search(
        r"([A-Za-z0-9\u4e00-\u9fa5][A-Za-z0-9\u4e00-\u9fa5\-+]{0,30})\s*论文\s*是否引用了?\s*"
        r"([A-Za-z0-9\u4e00-\u9fa5][A-Za-z0-9\u4e00-\u9fa5\-+]{0,30})",
        q,
    )
    if m:
        return m.group(1).strip(), m.group(2).strip()
    m = re.search(
        r"([A-Za-z0-9\u4e00-\u9fa5][A-Za-z0-9\u4e00-\u9fa5\-+]{0,30})\s*论文\s*有没有引用\s*"
        r"([A-Za-z0-9\u4e00-\u9fa5][A-Za-z0-9\u4e00-\u9fa5\-+]{0,30})",
        q,
    )
    if m:
        return m.group(1).strip(), m.group(2).strip()
    m = re.search(
        r"does\s+(.+?)\s+cite\s+(.+?)(?:\?|$)",
        q,
        re.IGNORECASE,
    )
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return "", ""


def extract_cited_paper_query(question: str) -> str:
    q = (question or "").strip()
    m = re.search(
        r"([A-Za-z0-9\u4e00-\u9fa5][A-Za-z0-9\u4e00-\u9fa5\-+]{0,30})\s*论文\s*引用了哪些",
        q,
    )
    if m:
        return m.group(1).strip()
    m = re.search(
        r"which\s+papers?\s+does\s+(.+?)\s+cite",
        q,
        re.IGNORECASE,
    )
    if m:
        return m.group(1).strip()
    return ""


def detect_target_paper(question: str) -> Optional[str]:
    """从问题识别目标论文 paper_key（RAPTOR/CRAG/FLARE 等）。"""
    meta = resolve_paper_from_query(question or "")
    return meta.paper_key if meta else None


def expand_academic_query(question: str, paper_key: Optional[str] = None) -> str:
    """若问题中识别到论文，追加该论文的检索扩展词（通用机制）。"""
    q = (question or "").strip()
    key = paper_key or detect_target_paper(q)
    if not key:
        return q
    hints = get_academic_query_expansion(key)
    if hints and hints.lower() not in q.lower():
        return f"{q} {hints}"
    return q


def expand_bibliography_query(question: str) -> str:
    q = (question or "").strip()
    if not is_bibliography_question(q):
        return expand_academic_query(q)
    if _REF_CONTENT_RE.search(q):
        return expand_academic_query(q)
    return f"{q} References bibliography 参考文献"


async def resolve_file_ids_for_paper(
    paper_key: str,
    database_id: str,
    db: Optional[AsyncSession] = None,
) -> List[str]:
    """按动态目录或注册表 arXiv 文件名查找 file_id。"""
    from services.knowledge.paper_catalog_service import get_paper_catalog_service

    catalog_ids = await get_paper_catalog_service().resolve_file_ids_for_paper(
        paper_key, database_id
    )
    if catalog_ids:
        return catalog_ids

    meta = get_paper_by_key(paper_key)
    if not meta:
        return []

    async def _query(session: AsyncSession) -> List[str]:
        rows = (
            await session.execute(
                select(File).where(
                    File.database_id == database_id,
                    File.status.in_(["completed", "indexed"]),
                )
            )
        ).scalars().all()
        file_ids: List[str] = []
        for file_record in rows:
            resolved = resolve_paper_from_filename(file_record.filename or "")
            if resolved and resolved.paper_key == paper_key:
                file_ids.append(file_record.file_id)
                continue
            filename_lower = (file_record.filename or "").lower()
            for arxiv_id in meta.arxiv_ids:
                if arxiv_id in filename_lower:
                    file_ids.append(file_record.file_id)
                    break
        return file_ids

    if db is not None:
        return await _query(db)

    async with AsyncSessionLocal() as session:
        return await _query(session)


def chunk_has_reference_content(content: str) -> bool:
    return bool(_REF_CONTENT_RE.search(content or ""))


def merge_search_results(
    primary: List[SearchResult],
    secondary: List[SearchResult],
    max_total: int,
) -> List[SearchResult]:
    seen: set[str] = set()
    merged: List[SearchResult] = []
    for batch in (primary, secondary):
        for result in batch:
            key = result.chunk_id or f"{result.file_id}:{(result.content or '')[:48]}"
            if key in seen:
                continue
            seen.add(key)
            merged.append(result)
            if len(merged) >= max_total:
                return merged
    return merged


def _safe_console_text(text: str) -> str:
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    return text.encode(encoding, errors="replace").decode(encoding, errors="replace")


def log_retrieval_diagnostics(
    question: str,
    initial_top_k: int,
    rerank_top_k: int,
    results: List[SearchResult],
    *,
    bibliography: bool = False,
    single_file: bool = False,
    paper_key: Optional[str] = None,
) -> None:
    ref_hits = sum(
        1 for r in results if chunk_has_reference_content(r.content or "")
    )
    page_only = sum(1 for r in results if is_page_only_chunk(r.content or ""))
    print(
        _safe_console_text(
            f"[QA-Retrieve] question={question[:80]!r} "
            f"initial_top_k={initial_top_k} rerank_top_k={rerank_top_k} "
            f"bibliography={bibliography} single_file={single_file} "
            f"paper_key={paper_key} "
            f"final={len(results)} ref_chunks={ref_hits} page_only={page_only}"
        )
    )
    for index, result in enumerate(results[:12], start=1):
        content = result.content or ""
        preview = _safe_console_text(content[:80].replace("\n", " "))
        print(
            _safe_console_text(
                f"  [{index}] chunk_id={result.chunk_id} len={len(content)} "
                f"ref={chunk_has_reference_content(content)} "
                f"page_only={is_page_only_chunk(content)} preview={preview!r}"
            )
        )
